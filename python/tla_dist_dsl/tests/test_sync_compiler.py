# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native compiler/verifier and actual SDK link tests; separate from CPU mocks."""

import json
import re
import subprocess
from pathlib import Path
import pytest
import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla
from frontend.ops.comm.test_sync import DTYPES, slot
from catccos import tla_dist
from catccos.tla_dist.params import CompareOp, SignalOp, SyncTransport
from catccos.tla_dist.compiler import _execution
from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile


def lower(tmp_path, text):
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build TlaDistCompile for native verification")
    source = tmp_path / "sync.mlir"
    source.write_text(text)
    return subprocess.run([str(compiler), str(source), "-o", "-"], capture_output=True, text=True, check=False)


def mutate_constant_operand(text, operation_name, index, value):
    """Change the actual operand producer, independent of custom/generic syntax."""
    import math
    from catlass._mlir import ir
    from catlass.execution_lowering import _load_execution_dialects

    with ir.Context() as context, ir.Location.unknown():
        context.allow_unregistered_dialects = True
        _load_execution_dialects(context)
        module = ir.Module.parse(text)
        found = []

        def visit(operation):
            operation = getattr(operation, "operation", operation)
            if operation.name == operation_name:
                found.append(operation)
            for region in operation.regions:
                for block in region.blocks:
                    for child in block.operations:
                        visit(child)

        visit(module.operation)
        assert len(found) == 1
        producer = found[0].operands[index].owner
        producer = getattr(producer, "operation", producer)
        assert producer.name == "arith.constant"
        dtype = producer.results[0].type
        if isinstance(value, float):
            assert ir.FloatAttr(producer.attributes["value"]).value == 1.0
            producer.attributes["value"] = ir.FloatAttr.get(dtype, value)
            assert math.isnan(ir.FloatAttr(producer.attributes["value"]).value)
        else:
            assert ir.IntegerAttr(producer.attributes["value"]).value == 0
            producer.attributes["value"] = ir.IntegerAttr.get(dtype, value)
            assert ir.IntegerAttr(producer.attributes["value"]).value == value
        return module.operation.get_asm(print_generic_op_form=True)


@tla.kernel
def wait_kernel(counter: tla.Tensor, value):
    with tla.vector():
        tla_dist.wait_until(counter, value, cmp=CompareOp.GE)


@tla.kernel
def collective_kernel(transport: tla.Constexpr[SyncTransport], barrier: tla.Constexpr[bool]):
    with tla.vector():
        if tla.const_expr(barrier):
            tla_dist.barrier_all(transport)
        else:
            tla_dist.sync_all(transport)


@tla.kernel
def signal_kernel(counter: tla.Tensor, op: tla.Constexpr[SignalOp]):
    with tla.vector():
        tla_dist.signal(counter, 1, peer=0, op=op)


def compile_kernel(tmp_path, kernel, args):
    if _execution._find_hivmc_a5() is None:
        pytest.skip("configure CANN for actual device bitcode linkage")
    return tla_dist.compile(kernel, type_args=args, cache_dir=tmp_path)


@pytest.mark.parametrize("dtype", DTYPES)
def test_typed_wait_kernel_links(tmp_path, dtype):
    artifact = compile_kernel(tmp_path, wait_kernel, (slot(dtype), dtype(1)))
    assert artifact.kernel_binary_path.is_file()
    assert "tla_dist_wait_" in artifact.artifacts.LLVM


@pytest.mark.parametrize("transport", [SyncTransport.AUTO, SyncTransport.MTE, SyncTransport.RDMA, SyncTransport.UDMA])
@pytest.mark.parametrize("barrier", [False, True])
def test_collective_kernel_links(tmp_path, transport, barrier):
    artifact = compile_kernel(tmp_path, collective_kernel, (transport, barrier))
    text = artifact.artifacts.LLVM
    assert artifact.kernel_binary_path.is_file()
    assert ("tla_dist_barrier_all_" if barrier else "tla_dist_sync_all_") + transport.value in text
    metadata = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())["runtime_metadata"]
    assert metadata["kernel_mode"] == ("aiv_mte_sync" if transport is SyncTransport.MTE else "mix_aiv_1_0")
    assert metadata["aiv_subblock_count"] == 1
    assert metadata["collective_transports"] == [transport.value]
    assert metadata["sync_state_abi"] == (1 if transport is SyncTransport.UDMA else 0)
    assert metadata["sync_state_tail_bytes"] == (8 if transport is SyncTransport.UDMA else 0)
    if transport is SyncTransport.UDMA:
        from catccos.tla_dist._sync_binding import SyncExecutionArgs

        assert isinstance(artifact.execution_args, SyncExecutionArgs)
        assert not artifact.execution_args.kernel_abi.arguments
        assert "tla_dist.udma_state" in text

    if transport is not SyncTransport.MTE:
        assert "hivm.core_ratio<0, 1>" in text and "_mix_aiv" in text and "_mix_aic" not in text
    # Fresh/disk/in-memory restoration retains the actual logical mode and ABI.
    mtime = artifact.kernel_binary_path.stat().st_mtime_ns
    _execution._MEMORY_COMPILE_CACHE.clear()
    disk = compile_kernel(tmp_path, collective_kernel, (transport, barrier))
    memory = compile_kernel(tmp_path, collective_kernel, (transport, barrier))
    assert disk.kernel_binary_path.stat().st_mtime_ns == mtime
    assert disk.kernel_mode == memory.kernel_mode == artifact.kernel_mode
    assert disk.jit_module.entrypoint == memory.jit_module.entrypoint == artifact.jit_module.entrypoint
    if transport is SyncTransport.UDMA:
        assert isinstance(disk.execution_args, SyncExecutionArgs) and isinstance(
            memory.execution_args, SyncExecutionArgs
        )


@pytest.mark.parametrize("op", list(SignalOp))
def test_signal_kernel_links(tmp_path, op):
    artifact = compile_kernel(tmp_path, signal_kernel, (slot(), op))
    assert artifact.kernel_binary_path.is_file()
    text = artifact.artifacts.LLVM
    assert "tla_dist_signal_i32" in text
    assert "tla_dist.sync_resource_abi" in text
    assert "tla.ub_programmable_bytes = 192512" in text


@pytest.mark.parametrize("attribute", ["7 : i32", "0 : i64", '"ge"'])
def test_closed_compare_ir_rejected(tmp_path, attribute):
    text = wait_kernel.dump_mlir(type_args=(slot(), tla.Int32(1)))
    assert "cmp = 3 : i32" in text
    result = lower(tmp_path, text.replace("cmp = 3 : i32", f"cmp = {attribute}"))
    assert result.returncode != 0 and "cmp" in result.stderr


@pytest.mark.parametrize("code", [4, 5])
def test_transport_ir_unsupported(tmp_path, code):
    text = collective_kernel.dump_mlir(type_args=(SyncTransport.MTE, False))
    assert "transport = 1 : i32" in text
    result = lower(tmp_path, text.replace("transport = 1 : i32", f"transport = {code} : i32"))
    assert result.returncode != 0


def test_collective_divergence_rejected(tmp_path):
    @tla.kernel
    def kernel(value: tla.Int32):
        with tla.vector():
            if value == 0:
                tla_dist.sync_all()

    result = lower(tmp_path, kernel.dump_mlir(type_args=(tla.Int32(0),)))
    assert result.returncode != 0 and "dynamic if/while" in result.stderr


def test_add_s_mte3_event_zero_collision(tmp_path):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        event = tla.flag("user", tla.pipes.SCALAR, tla.pipes.MTE3, id=0)
        with tla.vector():
            tla.set_flag(event)
            tla.wait_flag(event)
            tla_dist.signal(counter, 1, peer=0, op=SignalOp.ADD)

    result = lower(tmp_path, kernel.dump_mlir(type_args=(slot(),)))
    assert result.returncode != 0 and "event 0" in result.stderr


@pytest.mark.parametrize(
    "dtype,value",
    [(tla.UInt8, 255), (tla.UInt16, 65535), (tla.UInt32, 2**32 - 1), (tla.UInt64, 2**63), (tla.UInt64, 2**64 - 1)],
)
def test_unsigned_literal_native_parse(tmp_path, dtype, value):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        with tla.vector():
            tla_dist.wait_until(counter, value)

    result = lower(tmp_path, kernel.dump_mlir(type_args=(slot(dtype),)))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("op", list(SignalOp))
def test_signal_resources_restrict_user_ub(tmp_path, op):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        ptr = tla.allocate((188 * 1024 + 32) // 4, tla.Int32, tla.AddressSpace.ub, 32)
        data = tla.make_tensor(
            ptr,
            tla.make_layout(
                tla.make_shape(1, (188 * 1024 + 32) // 4),
                tla.make_stride((188 * 1024 + 32) // 4, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        with tla.vector():
            data[0, 0] = 1
            tla_dist.signal(counter, 1, peer=0, op=op)

    result = lower(tmp_path, kernel.dump_mlir(type_args=(slot(),)))
    assert result.returncode != 0 and "188 KiB" in result.stderr


def test_other_event_zero_direction_remains_legal(tmp_path):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        event = tla.flag("user", tla.pipes.MTE2, tla.pipes.MTE3, id=0)
        with tla.vector():
            tla.set_flag(event)
            tla.wait_flag(event)
            tla_dist.signal(counter, 1, peer=0, op=SignalOp.ADD)

    result = lower(tmp_path, kernel.dump_mlir(type_args=(slot(),)))
    assert result.returncode == 0, result.stderr


def test_handwritten_signal_negative_peer_rejected(tmp_path):
    text = signal_kernel.dump_mlir(type_args=(slot(), SignalOp.SET))
    text = mutate_constant_operand(text, "tla_dist.signal", 2, -1)
    result = lower(tmp_path, text)
    assert result.returncode != 0 and "nonnegative" in result.stderr


@pytest.mark.parametrize("divergent", [False, True])
def test_collective_loop_bounds_require_local_uniformity(tmp_path, divergent):
    @tla.kernel
    def kernel(bound: tla.Int32):
        with tla.vector():
            if tla.const_expr(divergent):
                count = tla.arch.block_idx() + 1
            else:
                count = bound + tla.arch.block_num()
            for index in tla.range(count):
                tla_dist.sync_all(SyncTransport.MTE)

    result = lower(tmp_path, kernel.dump_mlir(type_args=(tla.Int32(2),)))
    if divergent:
        assert result.returncode != 0 and "uniform across local AIVs" in result.stderr
    else:
        assert result.returncode == 0, result.stderr


def test_handwritten_nan_is_rejected(tmp_path):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        with tla.vector():
            tla_dist.wait_until(counter, 1.0)

    text = kernel.dump_mlir(type_args=(slot(tla.Float32),))
    text = mutate_constant_operand(text, "tla_dist.wait_until", 1, float("nan"))
    result = lower(tmp_path, text)
    assert result.returncode != 0 and "NaN" in result.stderr


@pytest.mark.parametrize("kind", ["auto", "rdma", "set", "add", "mte", "udma", "wait"])
def test_shared_resource_static_budget_matrix(tmp_path, kind):
    from end_to_end import test_sync as common

    text = common.resource_guard.dump_mlir(
        type_args=(slot(), slot(shape=(1, 4)), tla.Int32(0), kind, False, 188 * 1024 + 32)
    )
    result = lower(tmp_path, text)
    if kind in ("auto", "rdma", "set", "add"):
        assert result.returncode != 0 and "188 KiB" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert "tla_dist.sync_resource_abi" not in result.stdout


@pytest.mark.parametrize("transport", [SyncTransport.AUTO, SyncTransport.RDMA])
def test_collective_reserved_event_zero_rejected(tmp_path, transport):
    @tla.kernel
    def kernel():
        event = tla.flag("user", tla.pipes.SCALAR, tla.pipes.MTE3, id=0)
        with tla.vector():
            tla.set_flag(event)
            tla.wait_flag(event)
            tla_dist.sync_all(transport)

    result = lower(tmp_path, kernel.dump_mlir(type_args=()))
    assert result.returncode != 0 and "event 0" in result.stderr


EVENT_DIRECTIONS = {
    "s-mte3": (tla.pipes.SCALAR, tla.pipes.MTE3, "S", "MTE3"),
    "mte3-s": (tla.pipes.MTE3, tla.pipes.SCALAR, "MTE3", "S"),
    "mte2-s": (tla.pipes.MTE2, tla.pipes.SCALAR, "MTE2", "S"),
}
EVENT_KINDS = ("auto-sync", "auto-barrier", "rdma-sync", "rdma-barrier", "set", "add", "mte", "udma", "wait")


def event_contract_kernel(kind, direction, event_id):
    src, dst, _, _ = EVENT_DIRECTIONS[direction]

    @tla.kernel
    def kernel(counter: tla.Tensor):
        event = tla.flag("user_across_shmem", src, dst, id=event_id)
        with tla.vector():
            tla.set_flag(event)
            if tla.const_expr(kind == "auto-sync"):
                tla_dist.sync_all(SyncTransport.AUTO)
            elif tla.const_expr(kind == "auto-barrier"):
                tla_dist.barrier_all(SyncTransport.AUTO)
            elif tla.const_expr(kind == "rdma-sync"):
                tla_dist.sync_all(SyncTransport.RDMA)
            elif tla.const_expr(kind == "rdma-barrier"):
                tla_dist.barrier_all(SyncTransport.RDMA)
            elif tla.const_expr(kind == "mte"):
                tla_dist.sync_all(SyncTransport.MTE)
            elif tla.const_expr(kind == "udma"):
                tla_dist.sync_all(SyncTransport.UDMA)
            elif tla.const_expr(kind == "wait"):
                tla_dist.wait_until(counter, 1)
            elif tla.const_expr(kind == "set"):
                tla_dist.signal(counter, 1, peer=0, op=SignalOp.SET)
            else:
                tla_dist.signal(counter, 1, peer=0, op=SignalOp.ADD)
            tla.wait_flag(event)

    return kernel


def compiler_rdma_backend():
    compiler = resolve_tla_dist_compile()
    assert compiler is not None
    return json.loads(Path(str(compiler) + ".json").read_text())["rdma_backend"]


@pytest.mark.parametrize("kind", EVENT_KINDS)
@pytest.mark.parametrize("direction", EVENT_DIRECTIONS)
@pytest.mark.parametrize("event_id", [-1, 0], ids=["automatic", "explicit-zero"])
def test_sync_event_direction_contract(tmp_path, kind, direction, event_id):
    kernel = event_contract_kernel(kind, direction, event_id)
    result = lower(tmp_path, kernel.dump_mlir(type_args=(slot(),)))
    roce = kind in ("auto-sync", "auto-barrier", "rdma-sync", "rdma-barrier", "set")
    reserved = (
        (direction == "s-mte3" and (roce or kind == "add"))
        or (direction == "mte3-s" and roce)
        or (direction == "mte2-s" and roce and compiler_rdma_backend() == "HNS_1825")
    )
    if event_id == 0 and reserved:
        assert result.returncode != 0 and "reserves event 0" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    _, _, src, dst = EVENT_DIRECTIONS[direction]
    events = re.findall(
        rf"hivm\.hir\.(?:set_flag|wait_flag)\[<PIPE_{src}>, <PIPE_{dst}>, <EVENT_ID(\d+)>\]",
        result.stdout,
    )
    assert events == ["1" if reserved else "0"] * 2, result.stdout


@pytest.mark.parametrize("direction", EVENT_DIRECTIONS)
def test_mixed_aic_only_event_zero_remains_legal(tmp_path, direction):
    from end_to_end import test_sync as common
    from test_sync_fixture_links import tensor

    src, dst, src_name, dst_name = EVENT_DIRECTIONS[direction]

    @tla.kernel
    def kernel(lhs: tla.Tensor, rhs: tla.Tensor, product: tla.Tensor):
        event = tla.flag("aic_only", src, dst, id=0)
        with tla.cube():
            tla.set_flag(event)
        common.cube_work(lhs, rhs, product)
        with tla.cube():
            tla.wait_flag(event)
        with tla.vector():
            tla_dist.sync_all(SyncTransport.RDMA)

    args = (tensor(tla.Float16, (16, 16)), tensor(tla.Float16, (16, 16)), tensor(tla.Float32, (32, 16)))
    result = lower(tmp_path, kernel.dump_mlir(type_args=args))
    assert result.returncode == 0, result.stderr
    assert "mmad" in result.stdout
    assert f"hivm.hir.set_flag[<PIPE_{src_name}>, <PIPE_{dst_name}>, <EVENT_ID0>]" in result.stdout
    assert f"hivm.hir.wait_flag[<PIPE_{src_name}>, <PIPE_{dst_name}>, <EVENT_ID0>]" in result.stdout


@pytest.mark.parametrize("kind", ["auto-sync", "rdma-sync"])
def test_automatic_reverse_event_kernel_links(tmp_path, kind):
    artifact = compile_kernel(tmp_path, event_contract_kernel(kind, "mte3-s", -1), (slot(),))
    assert artifact.kernel_binary_path.is_file()
    assert "hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID1>]" in artifact.artifacts.LLVM
    assert "tla_dist.sync_resource_abi = 3" in artifact.artifacts.LLVM
