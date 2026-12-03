# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Parameterised synchronization frontend contracts; no device pass is implied."""

import inspect
from enum import Enum, IntEnum

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla
from catlass.execution_lowering import TlaLoweringError

from catccos import tla_dist
from catccos.tla_dist.params import CompareOp, SyncTransport, SignalOp

DTYPES = (
    tla.Int8,
    tla.Int16,
    tla.Int32,
    tla.Int64,
    tla.UInt8,
    tla.UInt16,
    tla.UInt32,
    tla.UInt64,
    tla.Float32,
)


class IntLiteral(int):
    pass


class FloatLiteral(float):
    pass


def slot(dtype=tla.Int32, shape=(1, 1), *, space=tla.AddressSpace.gm):
    return tla.make_fake_tensor(
        dtype,
        shape,
        (shape[-1], 1) if len(shape) == 2 else (1,),
        addrspace=space,
        origin_shape=shape,
        coord=(0,) * len(shape),
        layout_tag=tla.arch.RowMajor,
    )


def wait_ir(dtype=tla.Int32, value=1, cmp=CompareOp.EQ, tensor=None):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        with tla.vector():
            tla_dist.wait_until(counter, value, cmp=cmp)

    return kernel.dump_mlir(type_args=(slot(dtype) if tensor is None else tensor,))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cmp", tuple(CompareOp))
def test_wait_until_matrix(dtype, cmp):
    text = wait_ir(dtype, 1.5 if dtype is tla.Float32 else 1, cmp)
    assert '"tla_dist.wait_until"' in text
    assert f"cmp = {tuple(CompareOp).index(cmp)} : i32" in text


@pytest.mark.parametrize(
    "dtype,value",
    [
        (tla.Int8, -128),
        (tla.Int8, 127),
        (tla.UInt8, 255),
        (tla.Int16, -32768),
        (tla.UInt16, 65535),
        (tla.Int32, -(2**31)),
        (tla.UInt32, 2**32 - 1),
        (tla.Int64, -(2**63)),
        (tla.Int64, 2**63 - 1),
        (tla.UInt64, 2**63),
        (tla.UInt64, 2**64 - 1),
        (tla.Float32, float("inf")),
        (tla.Float32, -float("inf")),
        (tla.Float32, 3.4028234663852886e38),
    ],
)
def test_wait_boundaries(dtype, value):
    assert '"tla_dist.wait_until"' in wait_ir(dtype, value)


@pytest.mark.parametrize(
    "dtype,value",
    [
        (tla.Int8, -129),
        (tla.Int8, 128),
        (tla.UInt8, -1),
        (tla.UInt8, 256),
        (tla.UInt64, 2**64),
        (tla.Int64, 2**63),
        (tla.Float32, float("nan")),
        (tla.Float32, 1e39),
        (tla.Float32, 10**1000),
        (tla.Int32, True),
        (tla.Float32, False),
        (tla.Int32, IntLiteral(1)),
        (tla.Float32, FloatLiteral(1.0)),
        (tla.Int32, tla.UInt32(1)),
    ],
)
def test_wait_bad_thresholds(dtype, value):
    error = pytest.raises(TlaLoweringError, wait_ir, dtype, value)
    assert str(error.value)


@pytest.mark.parametrize("masked", [False, True])
def test_runtime_threshold_requires_concrete_numeric_class(masked):
    class ThresholdSubclass(tla.Int32, width=32, dtype="i32", mlir_type=tla.Int32.mlir_type):
        pass

    if masked:

        class MaskedThreshold(ThresholdSubclass, width=32, dtype="i32", mlir_type=tla.Int32.mlir_type):
            @property
            def __class__(self):
                return tla.Int32

        value = MaskedThreshold(1)
    else:
        value = ThresholdSubclass(1)
    error = pytest.raises(TlaLoweringError, wait_ir, tla.Int32, value)
    assert error.match("runtime threshold must match counter dtype")


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Bool])
def test_wait_unsupported_dtype(dtype):
    error = pytest.raises(TlaLoweringError, wait_ir, dtype)
    assert error.match("unsupported counter dtype")


@pytest.mark.parametrize("shape", [(2,), (1, 2), (2, 1)])
def test_wait_rejects_non_slot(shape):
    error = pytest.raises(TlaLoweringError, wait_ir, tensor=slot(shape=shape))
    assert error.match("single-slot")


class Wrong(Enum):
    EQ = "eq"
    AIV = "aiv"
    SET = "set"


class WrongText(str, Enum):
    EQ = "eq"
    AUTO = "auto"
    SET = "set"


class WrongInt(IntEnum):
    VALUE = 0


@pytest.mark.parametrize(
    "bad", ["eq", 0, False, Wrong.EQ, SignalOp.SET, SyncTransport.AUTO, WrongText.EQ, WrongInt.VALUE]
)
def test_compare_requires_exact_enum(bad):
    error = pytest.raises(TlaLoweringError, wait_ir, cmp=bad)
    assert error.match("CompareOp member")


@pytest.mark.parametrize("transport", [SyncTransport.AUTO, SyncTransport.MTE])
@pytest.mark.parametrize("op", ["sync_all", "barrier_all"])
def test_collective_transport(transport, op):
    @tla.kernel
    def kernel(transport: tla.Constexpr[SyncTransport]):
        with tla.vector():
            getattr(tla_dist, op)(transport)

    text = kernel.dump_mlir(type_args=(transport,))
    assert f'transport = {0 if transport is SyncTransport.AUTO else 1} : i32' in text


@pytest.mark.parametrize(
    "bad", ["auto", 0, False, Wrong.EQ, SignalOp.SET, CompareOp.EQ, WrongText.AUTO, WrongInt.VALUE]
)
def test_transport_requires_exact_enum(bad):
    @tla.kernel
    def kernel():
        with tla.vector():
            tla_dist.sync_all(bad)

    with pytest.raises(TlaLoweringError, match="SyncTransport member"):
        kernel.dump_mlir(type_args=())


@pytest.mark.parametrize("transport", [SyncTransport.SDMA])
def test_transport_unsupported(transport):
    @tla.kernel
    def kernel():
        with tla.vector():
            tla_dist.barrier_all(transport)

    with pytest.raises(TlaLoweringError, match="reserved and not implemented"):
        kernel.dump_mlir(type_args=())


@pytest.mark.parametrize("name", ["sync_all", "barrier_all", "signal", "wait_until"])
def test_exports(name):
    assert name in tla_dist.__all__
    assert inspect.signature(getattr(tla_dist, name)).return_annotation in (None, "None")


@pytest.mark.parametrize(
    "module,name",
    [("collective", "sync_all"), ("collective", "barrier_all"), ("direct", "signal"), ("direct", "wait_until")],
)
def test_operation_group_and_package_exports_are_identical(module, name):
    assert getattr(getattr(tla_dist, module), name) is getattr(tla_dist, name)


@pytest.mark.parametrize("name", ["local_sync", "sync", "barrier", "fence", "CoreScope"])
def test_superseded_apis_not_exported(name):
    assert name not in tla_dist.__all__


@pytest.mark.parametrize("bad", ["set", 0, False, CompareOp.EQ, SyncTransport.MTE, WrongText.SET, WrongInt.VALUE])
def test_signal_requires_exact_enum(bad):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        with tla.vector():
            tla_dist.signal(counter, 1, peer=0, op=bad)

    with pytest.raises(TlaLoweringError, match="SignalOp member"):
        kernel.dump_mlir(type_args=(slot(),))
