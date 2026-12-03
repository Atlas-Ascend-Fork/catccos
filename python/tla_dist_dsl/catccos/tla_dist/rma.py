# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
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
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor

from ._comm import _as_integer_value, _build_scratch_operands, _event_id_attr, _tensor_descriptor
from .params import CopyMode, CopyParams, CopyTransport, CopyWqePipe

__all__ = ["remote_copy"]


def _build_remote_copy(
    dst: Tensor,
    src: Tensor,
    ub_tensor: Tensor | None,
    event_id: int | None,
    peer: IndexLike,
    params: CopyParams,
    loc: mlir_ir.Location | None,
) -> None:
    operation_name = "tla_dist.remote_copy"
    if not isinstance(params, CopyParams):
        raise TlaLoweringError(f"{operation_name} requires tla_dist.params.CopyParams")
    try:
        params._validate()
    except (TypeError, ValueError) as error:
        raise TlaLoweringError(f"{operation_name}: {error}") from error
    _core._require_category(operation_name, "dst", dst, "tensor", 0)
    _core._require_category(operation_name, "src", src, "tensor", 1)
    _core._require_frontend_state(operation_name)
    _runtime._require_enclosing_region(operation_name, "vector")
    dst_value, src_value = map(_core._as_value, (dst, src))
    dst_desc, src_desc = map(_tensor_descriptor, (dst_value, src_value))
    if dst_desc is None or src_desc is None:
        raise TlaLoweringError(f"{operation_name} requires tensor descriptors")
    route = (src_desc.addrspace.lower(), dst_desc.addrspace.lower())
    transport = CopyTransport(params.transport)
    mode = None if params.mode is None else CopyMode(params.mode)
    wqe_pipe = CopyWqePipe(params.wqe_pipe or CopyWqePipe.MTE3) if transport == CopyTransport.UDMA else None
    if route not in (("gm", "gm"), ("gm", "ub"), ("ub", "gm")):
        raise TlaLoweringError(f"{operation_name} requires GM -> GM, GM -> UB, or UB -> GM")
    if route == ("gm", "gm"):
        if mode is None:
            raise TlaLoweringError(f"{operation_name}: GM -> GM requires an explicit mode ('get' or 'put')")
    else:
        if transport != CopyTransport.MTE:
            raise TlaLoweringError(f"{operation_name}: GM <-> UB is only supported for MTE")
        required_mode = CopyMode.GET if route == ("gm", "ub") else CopyMode.PUT
        if mode is not None and mode != required_mode:
            route_name = "GM -> UB" if route == ("gm", "ub") else "UB -> GM"
            raise TlaLoweringError(f"{operation_name}: {route_name} requires mode='{required_mode.value}'")
        mode = required_mode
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
    if str(src_desc.element_type) not in ("bf16", "f32", "i32", "u32", "ui32"):
        raise TlaLoweringError(f"{operation_name} supports only bf16, f32, i32 and ui32 tensors")
    if transport in (CopyTransport.RDMA, CopyTransport.UDMA) and str(src_desc.element_type) not in ("bf16", "f32"):
        raise TlaLoweringError(f"{operation_name}: RDMA/UDMA support only bf16 and f32 tensors")
    if params.compact and route != ("ub", "gm"):
        raise TlaLoweringError(f"{operation_name}: compact requires UB -> GM")
    if params.atomic_mode == AtomicMode.ADD and str(src_desc.element_type) != "f32":
        raise TlaLoweringError(f"{operation_name}: atomic ADD currently requires f32 tensors")
    if params.atomic_mode == AtomicMode.ADD and route[1] != "gm":
        raise TlaLoweringError(f"{operation_name}: atomic ADD requires a GM destination")

    needs_scratch = route == ("gm", "gm") and not (transport == CopyTransport.UDMA and wqe_pipe == CopyWqePipe.S)
    qp_idx = params.qp_idx if transport in (CopyTransport.RDMA, CopyTransport.UDMA) else 0
    operands = [
        dst_value,
        src_value,
        _as_integer_value(peer, 32, loc=loc),
        _as_integer_value(qp_idx, 32, loc=loc),
    ]
    operands.extend(
        _build_scratch_operands(
            operation_name,
            needs_scratch,
            ub_tensor,
            event_id,
            src_desc.element_type if transport == CopyTransport.MTE else None,
        )
    )

    attributes: dict[str, mlir_ir.Attribute] = {
        "mode": mlir_ir.StringAttr.get(mode.value),
        "transport": mlir_ir.StringAttr.get(transport.value),
    }
    if event_id is not None:
        attributes["event_id"] = _event_id_attr(operation_name, event_id)
    if params.atomic_mode == AtomicMode.ADD:
        attributes["atomic_add"] = mlir_ir.UnitAttr.get()
    if params.compact:
        attributes["compact"] = mlir_ir.UnitAttr.get()
    if wqe_pipe is not None:
        attributes["wqe_pipe"] = mlir_ir.StringAttr.get(wqe_pipe.value)
    mlir_ir.Operation.create(
        operation_name,
        operands=operands,
        attributes=attributes,
        loc=loc,
    )


@dsl_user_op
def remote_copy(
    dst: Tensor,
    src: Tensor,
    params: CopyParams | None = None,
    *,
    peer: IndexLike,
    ub_tensor: Tensor | None = None,
    event_id: int | None = None,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Asynchronously copy a RowMajor BF16/FP32/Int32/UInt32 tile to/from a peer.

    The third argument contains copy parameters. ``qp_idx`` can be a runtime
    DSL integer for RDMA/UDMA and is ignored by MTE.
    The defaults are MTE transport and no atomic accumulation. GET resolves
    ``src`` on ``peer``; PUT resolves ``dst`` on ``peer``. GM->GM requires an
    explicit ``CopyParams(mode="get")`` or ``CopyParams(mode="put")``.

    GM->UB requires GET and UB->GM requires PUT, without scratch or an event
    ID inside. For GM<->UB, an unspecified mode (``None``) is inferred from
    the route; an explicit mode that conflicts with the route raises an error.
    GM->GM requires caller-owned UB scratch and a compile-time ``event_id``
    in 0..7. The compiler reserves this ID in every pipe direction used by
    the operation. UDMA scalar publication uses neither scratch nor an event
    ID. RDMA/UDMA require quiet before consuming results.

    Source and destination column strides must be provably 1. Row padding,
    dynamic shapes and dynamic row strides are supported. A dynamic column
    stride that cannot be proven to be 1 is rejected during device lowering.
    RDMA/UDMA split contiguous segments into NBI requests: at most
    UINT32_MAX // element_size elements for RDMA and 256 MiB // element_size
    for UDMA. Contiguous tiles are merged before splitting; padded tiles
    are split within each row. The caller waits for all requests with quiet.

    Return does not imply completion. The caller arranges completion waits,
    remote readiness and scratch reuse. MTE staging rows are padded to 32 B;
    control scratch capacity/alignment for other transports is caller-owned.
    ``compact=True`` selects compact UB rows for MTE UB->GM PUT, with row
    strides in elements instead of the normal 32-byte padding. Atomic ADD
    remains FP32-only and cannot be combined with compact mode.
    """
    _build_remote_copy(
        dst,
        src,
        ub_tensor,
        event_id,
        peer,
        CopyParams() if params is None else params,
        loc,
    )
