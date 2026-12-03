# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared operand and attribute builders for device communication."""

from __future__ import annotations

import math
import struct
from typing import Any

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.typing import Numeric
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor


def _as_integer_value(value: Any, width: int, *, loc: mlir_ir.Location | None) -> mlir_ir.Value:
    """Normalize a peer or count operand to the integer width used by the dialect."""
    resolved = _core._resolve_bound_value(value)
    signed = True
    if isinstance(resolved, Numeric):
        if not type(resolved).is_integer:
            raise TlaLoweringError(f"expected an integer communication operand, got {type(resolved).__name__}")
        signed = type(resolved).signed
        resolved = resolved.value if isinstance(resolved.value, (bool, int)) else resolved.ir_value(loc=loc)

    result_type = mlir_ir.IntegerType.get_signless(width)
    if isinstance(resolved, (bool, int)):
        return mlir_ir.Operation.create(
            "arith.constant",
            results=[result_type],
            attributes={"value": mlir_ir.IntegerAttr.get(result_type, int(resolved))},
            loc=loc,
        ).results[0]
    if isinstance(resolved, mlir_ir.Value):
        if isinstance(resolved.type, mlir_ir.IndexType):
            return mlir_ir.Operation.create(
                "arith.index_cast", operands=[resolved], results=[result_type], loc=loc
            ).results[0]
        if mlir_ir.IntegerType.isinstance(resolved.type):
            source_type = mlir_ir.IntegerType(resolved.type)
            if not source_type.is_signless:
                # Preserve signedness for extension before converting to signless bits.
                signed = source_type.is_signed
                resolved = mlir_ir.Operation.create(
                    "builtin.unrealized_conversion_cast",
                    operands=[resolved],
                    results=[mlir_ir.IntegerType.get_signless(source_type.width)],
                    loc=loc,
                ).results[0]
            if resolved.type == result_type:
                return resolved
            cast_name = "arith.trunci"
            if source_type.width < width:
                cast_name = "arith.extsi" if signed else "arith.extui"
            return mlir_ir.Operation.create(cast_name, operands=[resolved], results=[result_type], loc=loc).results[0]
    raise TlaLoweringError(f"expected an i{width}-like communication operand, got {type(value).__name__}")


def _tensor_descriptor(value: mlir_ir.Value) -> Any | None:
    try:
        return _core._tla_tensor_type_for_mlir_value(value)
    except TlaLoweringError:
        return None


def _build_scratch_operands(
    operation_name: str,
    required: bool,
    ub_tensor: Tensor | None,
    event_id: int | None,
    element_type: Any | None = None,
) -> list[mlir_ir.Value]:
    if required and (ub_tensor is None or event_id is None):
        raise TlaLoweringError(f"{operation_name} requires both a UB scratch tensor and event_id")
    if not required and (ub_tensor is not None or event_id is not None):
        raise TlaLoweringError(f"{operation_name}: this route does not accept ub_tensor or event_id")

    operands = []
    if ub_tensor is not None:
        _core._require_category(operation_name, "ub_tensor", ub_tensor, "tensor", 3)
        ub_value = _core._as_value(ub_tensor)
        ub_desc = _tensor_descriptor(ub_value)
        if ub_desc is None:
            raise TlaLoweringError(f"{operation_name} requires a UB tensor descriptor")
        if ub_desc.addrspace.lower() != "ub":
            raise TlaLoweringError(f"{operation_name} requires its scratch tensor in UB")
        if element_type is not None and str(ub_desc.element_type) != str(element_type):
            raise TlaLoweringError(f"{operation_name} requires identical src/UB dtypes")
        operands.append(ub_value)

    return operands


def _event_id_attr(operation_name: str, event_id: int) -> mlir_ir.IntegerAttr:
    value = _core._resolve_bound_value(event_id)
    if isinstance(value, Numeric) and type(value).is_integer:
        value = value.value
    if not isinstance(value, int) or isinstance(value, bool):
        raise TlaLoweringError(f"{operation_name}: event_id must be a compile-time integer")
    if not 0 <= value < 8:
        raise TlaLoweringError(f"{operation_name}: event_id must be in range 0..7")
    return mlir_ir.IntegerAttr.get(mlir_ir.IntegerType.get_signless(32), value)


def _enum_attr(name: str, value: Any, enum: type, mapping: dict) -> mlir_ir.IntegerAttr:
    value = _core._resolve_bound_value(value)
    if not isinstance(value, enum) or not any(value is member for member in mapping):
        raise TlaLoweringError(f"{name} requires {enum.__name__} member, got {type(value).__name__}")
    return mlir_ir.IntegerAttr.get(mlir_ir.IntegerType.get_signless(32), mapping[value])


def _require_simd(name: str) -> None:
    _runtime._require_enclosing_region(name, "vector")
    if _runtime._has_enclosing_region("vec.func"):
        raise TlaLoweringError(f"{name} requires the SIMD scalar body of tla.vector()")


def _index32(name: str, value: Any, *, minimum: int, loc: Any, maximum: int = 2**31 - 1) -> mlir_ir.Value:
    original = _core._resolve_bound_value(value)
    if isinstance(original, bool):
        raise TlaLoweringError(f"{name} requires an integer, got bool")
    if isinstance(original, Numeric) and (not type(original).is_integer or type(original).width == 1):
        raise TlaLoweringError(f"{name} requires Index or an integer no wider than 32 bits")
    resolved = original.value if isinstance(original, Numeric) else original
    if isinstance(original, Numeric) and type(original).width > 32 and not isinstance(resolved, int):
        raise TlaLoweringError(f"{name} runtime integer must be no wider than 32 bits")
    if isinstance(resolved, int):
        if not minimum <= resolved <= maximum:
            raise TlaLoweringError(f"{name} constant must be in [{minimum}, {maximum}]")
    elif (
        isinstance(resolved, mlir_ir.Value)
        and mlir_ir.IntegerType.isinstance(resolved.type)
        and mlir_ir.IntegerType(resolved.type).width > 32
    ):
        raise TlaLoweringError(f"{name} runtime integer must be no wider than 32 bits")
    return _as_integer_value(original, 32, loc=loc)


def _slot(name: str, tensor: Tensor) -> tuple[Any, Any, str]:
    _core._require_category(name, "counter", tensor, "tensor", 0)
    result = _core._as_value(tensor)
    desc = _tensor_descriptor(result)
    if desc is None or desc.addrspace.lower() != "gm":
        raise TlaLoweringError(f"{name} requires a symmetric GM tensor descriptor")
    shape = _core._flatten_tla_tuple(desc.shape)
    if len(shape) not in (1, 2) or any(dim != 1 for dim in shape):
        raise TlaLoweringError(f"{name} requires a provably single-slot shape (1,) or (1,1)")
    if desc.layout_tag.replace("_", "").lower() not in ("rowmajor", "columnmajor"):
        raise TlaLoweringError(f"{name} requires a linear layout")
    return result, desc, str(desc.element_type).replace("ui", "u")


def _threshold(name: str, value: Any, dtype: str, loc: Any) -> mlir_ir.Value:
    value = _core._resolve_bound_value(value)
    scalar_type = Numeric.from_dtype_token(dtype)
    if isinstance(value, Numeric):
        # Matching dtype requires the concrete Numeric class, not a user subclass.
        actual_class = type(value)
        if not isinstance(value, scalar_type) or actual_class is not scalar_type:
            raise TlaLoweringError(f"{name}: runtime threshold must match counter dtype {dtype}")
        constant = value.value
        if not isinstance(constant, (int, float, bool)):
            return value.ir_value()
        value = constant
    constant_class = type(value)
    if dtype == "f32":
        if not isinstance(value, (int, float)) or constant_class not in (int, float):
            raise TlaLoweringError(f"{name}: Float32 threshold requires int or float")
        try:
            original_finite = math.isfinite(value)
            value = struct.unpack("f", struct.pack("f", value))[0]
        except (OverflowError, struct.error) as error:
            raise TlaLoweringError(f"{name}: finite threshold outside Float32 range") from error
        if original_finite and not math.isfinite(value):
            raise TlaLoweringError(f"{name}: finite threshold outside Float32 range")
        if math.isnan(value):
            raise TlaLoweringError(f"{name}: NaN thresholds are unsupported")
    else:
        if not isinstance(value, int) or constant_class is not int:
            raise TlaLoweringError(f"{name}: integer threshold requires int (not bool)")
        bits = int(dtype[1:])
        low, high = (0, 2**bits - 1) if dtype.startswith("u") else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
        if not low <= value <= high:
            raise TlaLoweringError(f"{name}: threshold outside {dtype} range [{low}, {high}]")
    if dtype.startswith("u"):
        # arith.constant requires signless integers. Preserve the bits there,
        # then restore the descriptor's unsigned type through a bit-preserving
        # bridge cast. The lowering normalizes this cast before arithmetic.
        width = int(dtype[1:])
        unsigned_type = scalar_type.mlir_type()
        storage_type = mlir_ir.IntegerType.get_signless(width)
        bits = value - 2**width if value >= 2 ** (width - 1) else value
        constant = mlir_ir.Operation.create(
            "arith.constant",
            results=[storage_type],
            attributes={"value": mlir_ir.IntegerAttr.get(storage_type, bits)},
            loc=loc,
        ).results[0]
        return mlir_ir.Operation.create(
            "builtin.unrealized_conversion_cast",
            operands=[constant],
            results=[unsigned_type],
            loc=loc,
        ).results[0]
    return scalar_type(value).ir_value()
