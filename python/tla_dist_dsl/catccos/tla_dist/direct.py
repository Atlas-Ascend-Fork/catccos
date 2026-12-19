# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device PE queries and communication completion operations."""

from __future__ import annotations

from enum import IntEnum

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Bool, Float32, Int32, Numeric, as_numeric
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor

from ._comm import (
    _as_integer_value,
    _build_scratch_operands,
    _build_simt_udma_qp_idx_operand,
    _create_dist_op,
    _event_id_attr,
    _require_scalar_or_simt_region,
)
from .params import RDMARemoteCopyParams, UDMARemoteCopyParams


class ComparisonType(IntEnum):
    """Comparison codes from ACLSHMEM's aclshmem_cmp_op_type_t."""

    CMP_EQ = 0
    CMP_NE = 1
    CMP_GT = 2
    CMP_GE = 3
    CMP_LT = 4
    CMP_LE = 5


CMP_EQ = ComparisonType.CMP_EQ
CMP_NE = ComparisonType.CMP_NE
CMP_GT = ComparisonType.CMP_GT
CMP_GE = ComparisonType.CMP_GE
CMP_LT = ComparisonType.CMP_LT
CMP_LE = ComparisonType.CMP_LE


class SignalOp(IntEnum):
    """Signal update codes from ACLSHMEM's aclshmem_signal_op_type_t."""

    SIGNAL_SET = 0
    SIGNAL_ADD = 1


SIGNAL_SET = SignalOp.SIGNAL_SET
SIGNAL_ADD = SignalOp.SIGNAL_ADD

__all__ = [  # noqa: PLE0604 - enum member names are strings.
    "ComparisonType",
    *ComparisonType.__members__,
    "SignalOp",
    *SignalOp.__members__,
    "my_pe",
    "n_pes",
    "team_my_pe",
    "team_n_pes",
    "has_credit",
    "quiet",
    "quiet_block",
    "quiet_warp",
    "signal_op",
    "signal_wait",
    "wait",
    "wait_op",
]


def _pe_query(mnemonic, *teams, loc):
    name = f"tla_dist.{mnemonic}"
    if _require_scalar_or_simt_region(name):
        name = f"tla_dist.simt_{mnemonic}"
    operands = [_as_integer_value(team, 32, loc=loc) for team in teams]
    op = _create_dist_op(name, operands=operands, results=[mlir_ir.IntegerType.get_signless(32)], loc=loc)
    return Int32(op.results[0])


@dsl_user_op
def my_pe(*, loc=None) -> Int32:
    """Return the calling PE's WORLD rank."""
    return _pe_query("my_pe", loc=loc)


@dsl_user_op
def n_pes(*, loc=None) -> Int32:
    """Return the number of PEs in WORLD."""
    return _pe_query("n_pes", loc=loc)


@dsl_user_op
def team_my_pe(team: IndexLike, *, loc=None) -> Int32:
    """Return the calling PE's rank in team, or -1 for ACLSHMEM_TEAM_INVALID."""
    return _pe_query("team_my_pe", team, loc=loc)


@dsl_user_op
def team_n_pes(team: IndexLike, *, loc=None) -> Int32:
    """Return the number of PEs in team, or -1 for ACLSHMEM_TEAM_INVALID."""
    return _pe_query("team_n_pes", team, loc=loc)


def _credit_count_operand(count: IndexLike, loc: mlir_ir.Location | None) -> mlir_ir.Value:
    count = _core._resolve_bound_value(count)
    value = count.value if isinstance(count, Numeric) else count
    if (
        isinstance(count, Bool)
        or isinstance(value, bool)
        or (isinstance(value, mlir_ir.Value) and value.type == mlir_ir.IntegerType.get_signless(1))
    ):
        raise TlaLoweringError("wqe_bb_cnt must be an integer, got a boolean")
    if isinstance(value, int) and not 0 < value < 1 << 31:
        raise TlaLoweringError("wqe_bb_cnt must be an integer in [1, 2^31)")
    # Check dynamic counts against the SQ depth on device before narrowing.
    return _as_integer_value(count, 64, loc=loc)


@dsl_user_op
def has_credit(pe: IndexLike, params: UDMARemoteCopyParams, wqe_bb_cnt: IndexLike, *, loc=None) -> Bool:
    """Query UDMA SQ space without polling or reserving it. SIMT uses two BBs per DWQE."""
    name = "tla_dist.has_credit"
    if _require_scalar_or_simt_region(name):
        qp = _build_simt_udma_qp_idx_operand(name, params, loc)
        name = "tla_dist.simt_has_credit"
    else:
        if not isinstance(params, UDMARemoteCopyParams):
            raise TlaLoweringError(f"{name} requires UDMARemoteCopyParams")
        qp = _as_integer_value(params.qp_idx, 32, loc=loc)
    operands = [_as_integer_value(pe, 32, loc=loc), qp, _credit_count_operand(wqe_bb_cnt, loc)]
    op = _create_dist_op(name, operands=operands, results=[mlir_ir.IntegerType.get_signless(1)], loc=loc)
    return Bool(op.results[0])


@dsl_user_op
def quiet(
    pe: IndexLike,
    params: UDMARemoteCopyParams | RDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Wait for outstanding requests to pe on params.qp_idx.

    RDMA uses params.ub_workspace and params.event_id. UDMA quiet only needs
    the queue index, so the same parameters can be reused after submission.
    """
    name = "tla_dist.quiet"
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    if not isinstance(params, (UDMARemoteCopyParams, RDMARemoteCopyParams)):
        raise TlaLoweringError(f"{name} requires UDMARemoteCopyParams or RDMARemoteCopyParams")
    operands = [_as_integer_value(pe, 32, loc=loc), _as_integer_value(params.qp_idx, 32, loc=loc)]
    rdma = isinstance(params, RDMARemoteCopyParams)
    attributes = {"transport": mlir_ir.StringAttr.get("rdma" if rdma else "udma")}
    if rdma:
        operands.extend(_build_scratch_operands(name, True, params.ub_workspace, params.event_id))
        attributes["event_id"] = _event_id_attr(name, params.event_id)
    _create_dist_op(
        name,
        operands=operands,
        attributes=attributes,
        loc=loc,
    )


def _build_simt_quiet(scope, pe, params, loc):
    name = f"tla_dist.quiet_{scope}"
    _require_scalar_or_simt_region(name, simt_only=True)
    _create_dist_op(
        "tla_dist.simt_quiet",
        operands=[_as_integer_value(pe, 32, loc=loc), _build_simt_udma_qp_idx_operand(name, params, loc)],
        attributes={"scope": mlir_ir.StringAttr.get(scope)},
        loc=loc,
    )


@dsl_user_op
def quiet_warp(pe: IndexLike, params: UDMARemoteCopyParams, *, loc: mlir_ir.Location | None = None) -> None:
    """Wait for all outstanding UDMA requests on each warp's (pe, params.qp_idx) queue.

    All threads in the SIMT vector function must participate. Within each warp,
    use the same PE and queue as the matching warp submissions. Lane 0 polls
    for completion and the warp proceeds in lockstep without a block barrier.
    """
    _build_simt_quiet("warp", pe, params, loc)


@dsl_user_op
def quiet_block(pe: IndexLike, params: UDMARemoteCopyParams, *, loc: mlir_ir.Location | None = None) -> None:
    """Wait for all outstanding UDMA requests on the block's (pe, params.qp_idx) queue.

    All threads in the SIMT vector function must participate using the same PE
    and queue as the matching block submissions. Thread 0 polls for completion,
    then all threads synchronize at a block barrier before returning.
    """
    _build_simt_quiet("block", pe, params, loc)


def _comparison_code(signal_op, loc):
    signal_op = _core._resolve_bound_value(signal_op)
    if not isinstance(signal_op, ComparisonType):
        raise TlaLoweringError(f"signal_op must be a ComparisonType member such as tla_dist.CMP_EQ, got {signal_op!r}")
    return _as_integer_value(signal_op.value, 32, loc=loc)


def _signal_code(signal_op, loc):
    signal_op = _core._resolve_bound_value(signal_op)
    if not isinstance(signal_op, SignalOp):
        raise TlaLoweringError(f"signal_op must be a SignalOp member such as tla_dist.SIGNAL_SET, got {signal_op!r}")
    return _as_integer_value(signal_op.value, 32, loc=loc)


def _build_signal_wait_operands(name, signal_var, signal_val, loc):
    """Return the GM view's first-element address and the update or comparison value as MLIR operands."""
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    if _runtime._has_enclosing_region("vec.func"):
        raise TlaLoweringError(f"{name} requires the scalar body of tla.vector()")
    _core._require_category(name, "signal_var", signal_var, "tensor", 0)
    ptr = _core._emit_tensor_ptr_with_coord(_core._as_value(signal_var), loc=loc)
    if ptr.memspace != _core.AddressSpace.gm:
        raise TlaLoweringError(f"{name} requires a GM tensor")
    dtype = ptr.dtype
    if name.startswith("tla_dist.signal") and dtype is not Int32:
        raise TlaLoweringError(f"{name} requires an Int32 signal word")
    if dtype is Float32:
        scalar = as_numeric(_core._resolve_bound_value(signal_val)).to(Float32, loc=loc).ir_value(loc=loc)
    elif mlir_ir.IntegerType.isinstance(ptr.pointee) and dtype.width in (8, 16, 32, 64):
        scalar = _as_integer_value(signal_val, dtype.width, loc=loc)
    else:
        raise TlaLoweringError(f"{name} requires an integer or Float32 word")
    return ptr.value, scalar


@dsl_user_op
def signal_op(signal_var: Tensor, signal_val: IndexLike, signal_op: SignalOp, pe: IndexLike, *, loc=None) -> None:
    """Apply SIGNAL_SET or SIGNAL_ADD to the first Int32 element of signal_var on pe."""
    name = "tla_dist.signal_op"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    operands = [ptr, scalar, _signal_code(signal_op, loc), _as_integer_value(pe, 32, loc=loc)]
    _create_dist_op(name, operands=operands, loc=loc)


@dsl_user_op
def signal_wait(signal_var: Tensor, signal_op: ComparisonType, signal_val: IndexLike, *, loc=None) -> Int32:
    """Compare the first local Int32 element of signal_var with signal_val using signal_op and return the observed value."""
    name = "tla_dist.signal_wait"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    op = _create_dist_op(name, operands=[ptr, _comparison_code(signal_op, loc), scalar], results=[scalar.type], loc=loc)
    return Int32(op.results[0])


@dsl_user_op
def wait_op(signal_var: Tensor, signal_op: ComparisonType, signal_val, *, loc=None) -> None:
    """Wait until the first element of signal_var satisfies the comparison with signal_val."""
    name = "tla_dist.wait_op"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    _create_dist_op(name, operands=[ptr, _comparison_code(signal_op, loc), scalar], loc=loc)


@dsl_user_op
def wait(signal_var: Tensor, signal_val, *, loc=None) -> None:
    """Wait until the first local integer or Float32 element differs from signal_val."""
    name = "tla_dist.wait"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    _create_dist_op(name, operands=[ptr, scalar], loc=loc)
