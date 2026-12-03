# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Public surface and exact-value frontend contracts, independent of devices."""

import inspect
from enum import Enum, IntEnum
import pytest
import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla
from catlass.execution_lowering import TlaLoweringError
from catccos import tla_dist
from catccos.tla_dist.params import CompareOp, SignalOp, SyncTransport

DTYPES = tuple(
    getattr(tla, name) for name in ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float32")
)


def slot(dtype=tla.Int32, shape=(1, 1), space=tla.AddressSpace.gm):
    return tla.make_fake_tensor(
        dtype,
        shape,
        (shape[-1], 1) if len(shape) == 2 else (1,),
        addrspace=space,
        origin_shape=shape,
        coord=(0,) * len(shape),
        layout_tag=tla.arch.RowMajor,
    )


def emit(kind="wait", tensor=None, value=1, choice=None):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        with tla.vector():
            if tla.const_expr(kind == "wait"):
                tla_dist.wait_until(counter, value, cmp=CompareOp.EQ if choice is None else choice)
            elif tla.const_expr(kind == "signal"):
                tla_dist.signal(counter, value, peer=0, op=SignalOp.SET if choice is None else choice)
            elif tla.const_expr(kind == "sync_all"):
                tla_dist.sync_all(SyncTransport.AUTO if choice is None else choice)
            else:
                tla_dist.barrier_all(SyncTransport.AUTO if choice is None else choice)

    return kernel.dump_mlir(type_args=(slot() if tensor is None else tensor,))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cmp", tuple(CompareOp))
def test_wait_matrix(dtype, cmp):
    text = emit(tensor=slot(dtype), value=1.5 if dtype is tla.Float32 else 1, choice=cmp)
    assert f"cmp = {tuple(CompareOp).index(cmp)} : i32" in text


@pytest.mark.parametrize(
    "dtype,value,valid",
    [
        (tla.Int8, -128, True),
        (tla.Int64, -(2**63), True),
        (tla.UInt64, 2**63, True),
        (tla.UInt64, 2**64 - 1, True),
        (tla.Float32, float("inf"), True),
        (tla.Float32, -float("inf"), True),
        (tla.Float32, 3.4028234663852886e38, True),
        (tla.Int8, 128, False),
        (tla.UInt8, -1, False),
        (tla.UInt64, 2**64, False),
        (tla.Float32, float("nan"), False),
        (tla.Float32, 1e39, False),
        (tla.Float32, 10**1000, False),
        (tla.Int32, True, False),
        (tla.Int32, tla.UInt32(1), False),
    ],
)
def test_threshold(dtype, value, valid):
    if valid:
        assert '"tla_dist.wait_until"' in emit(tensor=slot(dtype), value=value)
    else:
        error = pytest.raises(TlaLoweringError, emit, tensor=slot(dtype), value=value)
        assert str(error.value)


class Foreign(str, Enum):
    VALUE = "auto"


class ForeignInt(IntEnum):
    VALUE = 0


@pytest.mark.parametrize(
    "kind,enum",
    [("wait", CompareOp), ("signal", SignalOp), ("sync_all", SyncTransport), ("barrier_all", SyncTransport)],
)
def test_strict_enums_and_exports(kind, enum):
    for invalid in (next(iter(enum)).value, 0, False, Foreign.VALUE, ForeignInt.VALUE):
        error = pytest.raises(TlaLoweringError, emit, kind, choice=invalid)
        assert error.match(enum.__name__ + " member")
    name = {"wait": "wait_until", "signal": "signal"}.get(kind, kind)
    group = tla_dist.direct if kind in ("wait", "signal") else tla_dist.collective
    assert name in tla_dist.__all__ and getattr(group, name) is getattr(tla_dist, name)
    assert inspect.signature(getattr(group, name)).return_annotation in (None, "None")
    for member in enum:
        if member is SyncTransport.SDMA:
            assert pytest.raises(TlaLoweringError, emit, kind, choice=member).match("reserved")
        else:
            assert '"tla_dist.' in emit(kind, choice=member)


@pytest.mark.parametrize(
    "tensor",
    [slot(tla.Bool), slot(tla.Float16), slot(tla.BFloat16), slot(shape=(1, 2)), slot(space=tla.AddressSpace.ub)],
)
def test_bad_slots(tensor):
    assert str(pytest.raises(TlaLoweringError, emit, tensor=tensor).value)


def test_exact_dynamic_threshold():
    class Masked(tla.Int32, width=32, dtype="i32", mlir_type=tla.Int32.mlir_type):
        @property
        def __class__(self):
            return tla.Int32

    assert pytest.raises(TlaLoweringError, emit, value=Masked(1)).match("runtime threshold")
