# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""WORLD arrival and completion collectives."""

from __future__ import annotations

from typing import Any

from catlass import core_api as _core
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.execution_lowering import TlaLoweringError

from ._comm import _enum_attr, _require_simd
from .params import SyncTransport

__all__ = ["sync_all", "barrier_all"]

_TRANSPORT = {
    SyncTransport.AUTO: 0,
    SyncTransport.MTE: 1,
    SyncTransport.RDMA: 2,
    SyncTransport.UDMA: 3,
    SyncTransport.SDMA: 4,
}


def _collective(name: str, transport: SyncTransport, loc: Any) -> None:
    _core._require_frontend_state(name)
    _require_simd(name)
    attr = _enum_attr("transport", transport, SyncTransport, _TRANSPORT)
    transport = _core._resolve_bound_value(transport)
    if transport == SyncTransport.SDMA:
        raise TlaLoweringError(f"{name}: sdma collective transport is reserved and not implemented")
    mlir_ir.Operation.create(name, attributes={"transport": attr}, loc=loc)


@dsl_user_op
def sync_all(transport: SyncTransport = SyncTransport.AUTO, *, loc: mlir_ir.Location | None = None) -> None:
    """WORLD arrival of all AIVs; outstanding NBI requests are not completed."""
    _collective("tla_dist.sync_all", transport, loc)


@dsl_user_op
def barrier_all(transport: SyncTransport = SyncTransport.AUTO, *, loc: mlir_ir.Location | None = None) -> None:
    """Complete the selected transport domain, then synchronize WORLD AIVs.

    AUTO preserves standard SHMEM completion; MTE completes local MTE work,
    RDMA drains its configured QPs, and UDMA completes the default QP/shared
    jetty group. Nondefault UDMA QPs require their matching quiet. All actual
    AIVs and WORLD PEs must participate in the same order.
    """
    _collective("tla_dist.barrier_all", transport, loc)
