# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Transport-specific parameters for remote copies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from catlass import core_api as _core
from catlass import params as _catlass_params
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor


class UDMAOrder(IntEnum):
    NO = 0b000
    RO = 0b101
    SO = 0b110


@dataclass(frozen=True)
class UDMAOpConfig:
    """Compile-time WQE ordering controls for vector UDMA GET and PUT."""

    order: UDMAOrder = UDMAOrder.NO
    fence: bool = False

    def __post_init__(self):
        if type(self.order) is not UDMAOrder:
            raise TypeError("order must be a params.UDMAOrder member")
        if type(self.fence) is not bool:
            raise TypeError("fence must be a bool")


class Action(Enum):
    """Compile-time publication policy for a UDMA GET or PUT."""

    IMMEDIATE = 0
    DEFER = 1
    SUBMIT = 2


# TLA accepts dataclass constructors inside device control flow. Keep the
# handle opaque and compare it by identity, without tracing its private slots.
@dataclass(init=False, eq=False, repr=False)
class SubmitState:
    """Device-local state shared by the deferred requests and their final submit."""

    __slots__ = ("_owner", "_value")

    @dsl_user_op
    def __init__(self, *, loc=None):
        from ._comm import _create_dist_op

        name = "tla_dist.submit_state"
        _core._require_frontend_state(name)
        _runtime._require_enclosing_region(name, "vector")
        if _runtime._has_enclosing_region("vec.func"):
            raise TlaLoweringError(f"{name} requires the scalar body of tla.vector()")
        self._owner = _runtime._current_frontend_state()
        self._value = _create_dist_op(name, results=[mlir_ir.IntegerType.get_signless(64)], loc=loc).results[0]

    def _operand(self):
        if getattr(self, "_owner", None) is not _runtime._current_frontend_state():
            raise TlaLoweringError("submit_state must be created in this kernel")
        return self._value


class RemoteCopyParams:
    """Base type for the transport-specific get_nbi and put_nbi parameters."""


@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    atomic_mode: _catlass_params.AtomicMode = _catlass_params.AtomicMode.NONE
    compact: bool = False
    ub_workspace: Tensor | None = None
    event_id: int | None = None


@dataclass
class UDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: _catlass_params.AtomicMode = _catlass_params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None
    action: Action = field(default=Action.IMMEDIATE, kw_only=True)
    submit_state: SubmitState | None = field(default=None, kw_only=True)
    op_config: UDMAOpConfig = field(default_factory=UDMAOpConfig, kw_only=True)

    def __post_init__(self):
        if type(self.op_config) is not UDMAOpConfig:
            raise TypeError("op_config must be a params.UDMAOpConfig")
        if type(self.action) is not Action:
            raise TypeError("action must be a params.Action member")
        if self.action is Action.IMMEDIATE:
            if self.submit_state is not None:
                raise ValueError("IMMEDIATE requires submit_state=None")
        elif type(self.submit_state) is not SubmitState:
            raise TypeError("DEFER and SUBMIT require a SubmitState")

    # A Python assignment inside a device branch would mutate both traced paths.
    def __setattr__(self, name, value):
        if name in ("action", "submit_state", "op_config") and name in self.__dict__:
            raise AttributeError(f"{name} is fixed at construction; use separate UDMA parameters")
        super().__setattr__(name, value)


@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: _catlass_params.AtomicMode = _catlass_params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


__all__ = [
    "Action",
    "MTERemoteCopyParams",
    "RDMARemoteCopyParams",
    "RemoteCopyParams",
    "SubmitState",
    "UDMAOpConfig",
    "UDMAOrder",
    "UDMARemoteCopyParams",
]
