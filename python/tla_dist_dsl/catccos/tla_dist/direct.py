# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device communication completion operations."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor

from ._comm import _as_integer_value, _build_scratch_operands, _event_id_attr
from .params import CopyParams, CopyTransport

__all__ = ["quiet"]


@dsl_user_op
def quiet(
    params: CopyParams,
    *,
    peer: IndexLike,
    ub_tensor: Tensor | None = None,
    event_id: int | None = None,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Wait for earlier GET/PUT requests to peer on params.transport and params.qp_idx.

    RDMA requires UB scratch and a compile-time event_id in 0..7. The compiler
    reserves the ID in all synchronization directions used by the backend.
    UDMA quiet accepts neither scratch nor event_id.
    """
    name = "tla_dist.quiet"
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    if not isinstance(params, CopyParams):
        raise TlaLoweringError(f"{name} requires tla_dist.params.CopyParams")
    transport = params.transport
    if transport not in (CopyTransport.RDMA, CopyTransport.UDMA):
        raise TlaLoweringError(f"{name} requires rdma or udma transport")
    transport = CopyTransport(transport)
    operands = [_as_integer_value(peer, 32, loc=loc), _as_integer_value(params.qp_idx, 32, loc=loc)]
    operands.extend(_build_scratch_operands(name, transport == CopyTransport.RDMA, ub_tensor, event_id))
    attributes = {"transport": mlir_ir.StringAttr.get(transport.value)}
    if event_id is not None:
        attributes["event_id"] = _event_id_attr(name, event_id)
    mlir_ir.Operation.create(
        name,
        operands=operands,
        attributes=attributes,
        loc=loc,
    )
