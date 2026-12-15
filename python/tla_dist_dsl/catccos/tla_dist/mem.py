# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Symmetric device memory address translation."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla import Pointer

from ._comm import _as_integer_value, _create_dist_op

__all__ = ["shmem_ptr"]


@dsl_user_op
def shmem_ptr(ptr: Pointer, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> Pointer:
    """Translate a symmetric GM pointer into a GM pointer on a world PE.

    Call in a scalar or SIMT body of ``tla.vector()``. The caller supplies a valid PE
    with a directly accessible mapping and arranges synchronization for later
    accesses. The result uses the input pointer's type and declared byte alignment.
    """
    name = "tla_dist.shmem_ptr"
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    if _runtime._has_enclosing_region("vec.func") and not _runtime._in_simt_vec_func():
        raise TlaLoweringError(f"{name} requires a scalar or SIMT body of tla.vector()")

    _core._require_category(name, "ptr", ptr, "pointer", 0)
    source = _core._coerce_pointer_arg(ptr)
    if source.memspace != _core.AddressSpace.gm:
        raise TlaLoweringError(f"{name} requires a symmetric GM pointer")
    pe_value = _as_integer_value(pe, 32, loc=loc)
    if _runtime._in_simt_vec_func():
        name = "tla_dist.simt_shmem_ptr"
    op = _create_dist_op(name, operands=[source.value, pe_value], results=[source.value.type], loc=loc)
    return _core._Pointer(op.results[0])
