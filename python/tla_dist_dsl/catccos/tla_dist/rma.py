# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One-sided remote memory access operations."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Numeric, as_numeric
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor

from ._comm import (
    _as_integer_value,
    _build_scratch_operands,
    _build_simt_udma_qp_idx_operand,
    _create_dist_op,
    _event_id_attr,
    _require_scalar_or_simt_region,
    _tensor_descriptor,
)
from ._rma_types import supports_remote_copy
from .params import (
    Action,
    MTERemoteCopyParams,
    RDMARemoteCopyParams,
    RemoteCopyParams,
    UDMAOrder,
    UDMARemoteCopyParams,
)

__all__ = [
    "g",
    "get",
    "get_block",
    "get_nbi",
    "get_nbi_block",
    "get_nbi_warp",
    "get_warp",
    "p",
    "put",
    "put_block",
    "put_nbi",
    "put_nbi_block",
    "put_nbi_warp",
    "put_warp",
]


def _validate_contiguous_tensor(name, arg):
    _core._require_category(name, "view", arg, "tensor", 0)
    value = _core._as_value(arg)
    desc = _tensor_descriptor(value)
    if desc is None:
        raise TlaLoweringError(f"{name} requires a tensor descriptor")
    shape = tuple(_core._flatten_tla_tuple(desc.origin_shape))
    stride = tuple(_core._flatten_tla_tuple(desc.stride))
    if len(shape) != len(stride) or not 1 <= len(shape) <= 2:
        raise TlaLoweringError(f"{name} requires a contiguous rank-1 or rank-2 view")
    if any(not isinstance(e, int) or e < 0 for e in shape):
        raise TlaLoweringError(f"{name} requires known logical extents")
    # A compact column-major view is also one contiguous range in memory.
    layout = desc.layout_tag.replace("_", "").lower()
    if layout not in ("rowmajor", "columnmajor", "vectorlayout"):
        raise TlaLoweringError(f"{name} requires a linear tensor layout")
    axes = tuple(zip(shape, stride, strict=True))
    count = 1
    for extent, step in axes if layout == "columnmajor" else reversed(axes):
        if extent > 1 and step != count:
            raise TlaLoweringError(f"{name} requires a provably contiguous view with known logical extents")
        count *= extent
    dtype = Numeric.from_dtype_token(desc.element_type)
    if dtype.dtype not in ("f16", "bf16", "f32") and not (dtype.is_integer and dtype.width in (8, 16, 32, 64)):
        raise TlaLoweringError(f"{name} does not support dtype {desc.element_type}")
    return value, dtype, desc.addrspace.lower(), count


def _validate_scalar_gm_tensor(name, tensor):
    value, dtype, space, count = _validate_contiguous_tensor(name, tensor)
    if count != 1 or space != "gm":
        raise TlaLoweringError(f"{name} requires a single-element symmetric GM view")
    return value, dtype


@dsl_user_op
def p(
    dst: Tensor,
    src: Numeric | float,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Write one scalar to dst on the target PE."""
    simt = _require_scalar_or_simt_region("tla_dist.p")
    name = "tla_dist.simt_p" if simt else "tla_dist.p"
    target, dtype = _validate_scalar_gm_tensor(name, dst)
    scalar = as_numeric(_core._resolve_bound_value(src)).to(dtype, loc=loc)
    value = _as_integer_value(scalar, dtype.width, loc=loc) if dtype.is_integer else scalar.ir_value(loc=loc)
    _create_dist_op(name, operands=[target, value, _as_integer_value(pe, 32, loc=loc)], loc=loc)


@dsl_user_op
def g(src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> Numeric:
    """Read one scalar from src on the target PE."""
    simt = _require_scalar_or_simt_region("tla_dist.g")
    name = "tla_dist.simt_g" if simt else "tla_dist.g"
    source, dtype = _validate_scalar_gm_tensor(name, src)
    ty = mlir_ir.IntegerType.get_signless(dtype.width) if dtype.is_integer else dtype.mlir_type(source.type.context)
    op = _create_dist_op(name, operands=[source, _as_integer_value(pe, 32, loc=loc)], results=[ty], loc=loc)
    result = op.results[0]
    # Scalar UInt expects an unsigned MLIR value, while SIMT keeps signless integers.
    if not simt and dtype.is_integer and not dtype.signed:
        result = _core._as_unsigned_view(result, dtype.width, loc=loc)
    return dtype(result)


def _build_linear_copy(direction, scope, nbi, dst, src, pe, params, loc):
    name = "tla_dist." + direction + ("_nbi" if nbi else "") + ("_" + scope if scope != "thread" else "")
    simt = _require_scalar_or_simt_region(name, simt_only=scope != "thread")
    target, dst_dtype, dst_space, dst_count = _validate_contiguous_tensor(name, dst)
    source, src_dtype, src_space, src_count = _validate_contiguous_tensor(name, src)
    remote, local = (dst_space, src_space) if direction == "put" else (src_space, dst_space)
    local_spaces = ("gm", "ub") if simt else ("gm",)
    if remote != "gm" or local not in local_spaces:
        raise TlaLoweringError(f"{name} requires a remote GM view and supported local memory")
    if src_dtype != dst_dtype:
        raise TlaLoweringError(f"{name} requires identical src/dst dtypes")
    count = min(dst_count, src_count)
    if count > 0xFFFFFFFF:
        raise TlaLoweringError(f"{name}: element count exceeds uint32")
    operands = [
        target,
        source,
        _as_integer_value(count, 32, loc=loc),
        _as_integer_value(pe, 32, loc=loc),
    ]
    if nbi and scope != "thread":
        if not isinstance(params, (MTERemoteCopyParams, UDMARemoteCopyParams)):
            raise TlaLoweringError(f"{name} requires MTERemoteCopyParams or UDMARemoteCopyParams")
        if isinstance(params, MTERemoteCopyParams) and (
            params.atomic_mode != AtomicMode.NONE
            or params.compact
            or params.ub_workspace is not None
            or params.event_id is not None
        ):
            raise TlaLoweringError(f"{name}: SIMT MTE supports only default MTERemoteCopyParams fields")
    if isinstance(params, UDMARemoteCopyParams):
        if local != "gm":
            raise TlaLoweringError(f"{name}: UDMA requires grouped GM-to-GM NBI")
        # The IR carries elements. UDMA limits and its runtime ABI use bytes.
        byte_count = count * src_dtype.width // 8
        if not 2 <= byte_count <= 256 * 1024 * 1024:
            raise TlaLoweringError(f"{name}: UDMA requests must transfer 2 bytes to 256 MiB")
        operands.append(_build_simt_udma_qp_idx_operand(name, params, loc))
    mnemonic = ("simt_" if simt else "") + direction + ("_nbi" if nbi else "")
    attrs = {"scope": mlir_ir.StringAttr.get(scope)} if simt else {}
    _create_dist_op(f"tla_dist.{mnemonic}", operands=operands, attributes=attrs, loc=loc)


@dsl_user_op
def put(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None:
    """Put a contiguous view in thread scope."""
    _build_linear_copy("put", "thread", False, dst, src, pe, None, loc)


@dsl_user_op
def put_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None:
    """Put a contiguous view in warp scope."""
    _build_linear_copy("put", "warp", False, dst, src, pe, None, loc)


@dsl_user_op
def put_nbi_warp(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Put a contiguous view in warp scope."""
    _build_linear_copy("put", "warp", True, dst, src, pe, params, loc)


@dsl_user_op
def put_block(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None:
    """Put a contiguous view in block scope."""
    _build_linear_copy("put", "block", False, dst, src, pe, None, loc)


@dsl_user_op
def put_nbi_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Put a contiguous view in block scope."""
    _build_linear_copy("put", "block", True, dst, src, pe, params, loc)


@dsl_user_op
def get(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None:
    """Get a contiguous view in thread scope."""
    _build_linear_copy("get", "thread", False, dst, src, pe, None, loc)


@dsl_user_op
def get_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None:
    """Get a contiguous view in warp scope."""
    _build_linear_copy("get", "warp", False, dst, src, pe, None, loc)


@dsl_user_op
def get_nbi_warp(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Get a contiguous view in warp scope."""
    _build_linear_copy("get", "warp", True, dst, src, pe, params, loc)


@dsl_user_op
def get_block(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None:
    """Get a contiguous view in block scope."""
    _build_linear_copy("get", "block", False, dst, src, pe, None, loc)


@dsl_user_op
def get_nbi_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Get a contiguous view in block scope."""
    _build_linear_copy("get", "block", True, dst, src, pe, params, loc)


def _build_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams,
    mode: str,
    loc: mlir_ir.Location | None,
) -> None:
    operation_name = f"tla_dist.{mode}_nbi"
    if isinstance(params, MTERemoteCopyParams):
        transport = "mte"
        qp_idx = 0
        compact = params.compact
        if not isinstance(compact, bool):
            raise TlaLoweringError(f"{operation_name}: compact must be a bool")
        if compact and params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError(f"{operation_name}: compact copy does not support atomic ADD")
    elif isinstance(params, (UDMARemoteCopyParams, RDMARemoteCopyParams)):
        transport = "udma" if isinstance(params, UDMARemoteCopyParams) else "rdma"
        qp_idx = params.qp_idx
        compact = False
        if params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError(f"{operation_name}: atomic ADD is only supported for MTE")
    else:
        raise TlaLoweringError(
            f"{operation_name} requires MTERemoteCopyParams, UDMARemoteCopyParams or RDMARemoteCopyParams"
        )
    if params.atomic_mode not in (AtomicMode.NONE, AtomicMode.ADD):
        raise TlaLoweringError(f"{operation_name}: atomic_mode must be AtomicMode.NONE or AtomicMode.ADD")
    _core._require_category(operation_name, "dst", dst, "tensor", 0)
    _core._require_category(operation_name, "src", src, "tensor", 1)
    _core._require_frontend_state(operation_name)
    _runtime._require_enclosing_region(operation_name, "vector")
    dst_value, src_value = map(_core._as_value, (dst, src))
    dst_desc, src_desc = map(_tensor_descriptor, (dst_value, src_value))
    if dst_desc is None or src_desc is None:
        raise TlaLoweringError(f"{operation_name} requires tensor descriptors")
    route = (src_desc.addrspace.lower(), dst_desc.addrspace.lower())
    if route not in (("gm", "gm"), ("gm", "ub"), ("ub", "gm")):
        raise TlaLoweringError(f"{operation_name} requires GM -> GM, GM -> UB, or UB -> GM")
    if route != ("gm", "gm"):
        if transport != "mte":
            raise TlaLoweringError(f"{operation_name}: GM <-> UB is only supported for MTE")
        required_mode = "get" if route == ("gm", "ub") else "put"
        if mode != required_mode:
            route_name = "GM -> UB" if required_mode == "get" else "UB -> GM"
            raise TlaLoweringError(f"{operation_name}: {route_name} requires {required_mode}_nbi")
    if str(src_desc.element_type) != str(dst_desc.element_type):
        raise TlaLoweringError(f"{operation_name} requires identical src/dst dtypes")
    if (
        src_desc.layout_tag.replace("_", "").lower() != "rowmajor"
        or dst_desc.layout_tag.replace("_", "").lower() != "rowmajor"
    ):
        raise TlaLoweringError(f"{operation_name} currently requires row-major tensors")
    for name, desc in (("src", src_desc), ("dst", dst_desc)):
        column_stride = _core._flatten_tla_tuple(desc.stride)[-1]
        # Dynamic metadata is checked against the materialized SSA descriptor
        # by communication lowering; a RowMajor tag alone is insufficient.
        if column_stride is not None and column_stride != 1:
            raise TlaLoweringError(f"{operation_name} requires {name} column stride of 1")
    if not supports_remote_copy(src_desc.element_type):
        raise TlaLoweringError(f"{operation_name}: unsupported remote copy element type {src_desc.element_type}")
    if compact and route != ("ub", "gm"):
        raise TlaLoweringError(f"{operation_name}: compact requires UB -> GM")
    if params.atomic_mode == AtomicMode.ADD and str(src_desc.element_type) != "f32":
        raise TlaLoweringError(f"{operation_name}: atomic ADD currently requires f32 tensors")
    if params.atomic_mode == AtomicMode.ADD and route[1] != "gm":
        raise TlaLoweringError(f"{operation_name}: atomic ADD requires a GM destination")

    operands = [
        dst_value,
        src_value,
        _as_integer_value(pe, 32, loc=loc),
        _as_integer_value(qp_idx, 32, loc=loc),
    ]
    operands.extend(
        _build_scratch_operands(
            operation_name,
            route == ("gm", "gm"),
            params.ub_workspace,
            params.event_id,
            src_desc.element_type if transport == "mte" else None,
        )
    )

    attributes: dict[str, mlir_ir.Attribute] = {
        "transport": mlir_ir.StringAttr.get(transport),
    }
    if isinstance(params, UDMARemoteCopyParams):
        config = params.op_config
        if config.order is not UDMAOrder.NO:
            attributes["order"] = mlir_ir.IntegerAttr.get(mlir_ir.IntegerType.get_signless(32), config.order.value)
        if config.fence:
            attributes["fence"] = mlir_ir.UnitAttr.get()
        if params.action is not Action.IMMEDIATE:
            action = {Action.DEFER: "defer", Action.SUBMIT: "submit"}[params.action]
            attributes["action"] = mlir_ir.StringAttr.get(action)
            operands.append(params.submit_state._operand())
    if params.event_id is not None:
        attributes["event_id"] = _event_id_attr(operation_name, params.event_id)
    if params.atomic_mode == AtomicMode.ADD:
        attributes["atomic_add"] = mlir_ir.UnitAttr.get()
    if compact:
        attributes["compact"] = mlir_ir.UnitAttr.get()
    _create_dist_op(
        operation_name,
        operands=operands,
        attributes=attributes,
        loc=loc,
    )


@dsl_user_op
def get_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Read src on the target PE into local dst. In SIMT, omit params or pass None to use MTE."""
    if _runtime._in_simt_vec_func():
        if params is not None:
            raise TlaLoweringError("SIMT get_nbi requires params to be omitted or None")
        return _build_linear_copy("get", "thread", True, dst, src, pe, None, loc)
    if params is None:
        raise TlaLoweringError(
            "tla_dist.get_nbi requires MTERemoteCopyParams, UDMARemoteCopyParams or RDMARemoteCopyParams"
        )
    _build_nbi(dst, src, pe, params, "get", loc)


@dsl_user_op
def put_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Write local src to dst on the target PE. In SIMT, omit params or pass None to use MTE."""
    if _runtime._in_simt_vec_func():
        if params is not None:
            raise TlaLoweringError("SIMT put_nbi requires params to be omitted or None")
        return _build_linear_copy("put", "thread", True, dst, src, pe, None, loc)
    if params is None:
        raise TlaLoweringError(
            "tla_dist.put_nbi requires MTERemoteCopyParams, UDMARemoteCopyParams or RDMARemoteCopyParams"
        )
    _build_nbi(dst, src, pe, params, "put", loc)
