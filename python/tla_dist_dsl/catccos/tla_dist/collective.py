# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collective device communication operations."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op

__all__ = ["barrier_all"]


@dsl_user_op
def barrier_all(*, loc: mlir_ir.Location | None = None) -> None:
    """Synchronize all ACLSHMEM ranks from an AIV/vector region."""
    _core._require_frontend_state("tla_dist.barrier_all")
    _runtime._require_enclosing_region("tla_dist.barrier_all", "vector")
    mlir_ir.Operation.create("tla_dist.barrier_all", loc=loc)
