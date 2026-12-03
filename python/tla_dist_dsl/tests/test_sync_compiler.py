# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real CLI verification and SDK links over the shared device fixtures."""

import json
import re
import subprocess
from pathlib import Path
import pytest
import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla
from catccos import tla_dist
from catccos.tla_dist.params import SignalOp, SyncTransport
from catccos.tla_dist.compiler import _execution
from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile
from frontend.ops.comm.test_sync import slot
from end_to_end import test_sync as common
from examples.comm.synchronization import synchronize
from frontend.ops.comm.test_sync import DTYPES


def lower(tmp_path, text):
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build TlaDistCompile for native verification")
    source = tmp_path / "sync.mlir"
    source.write_text(text)
    return subprocess.run([str(compiler), str(source), "-o", "-"], capture_output=True, text=True, check=False)


def mutate_constant_operand(text, operation_name, index, value):
    """Change the actual operand producer, independent of custom/generic syntax."""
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
            producer.attributes["value"] = ir.FloatAttr.get(dtype, value)
        else:
            producer.attributes["value"] = ir.IntegerAttr.get(dtype, value)
            assert ir.IntegerAttr(producer.attributes["value"]).value == value
        return module.operation.get_asm(print_generic_op_form=True)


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


EVENT_DIRECTIONS = {
    "s-mte3": (tla.pipes.SCALAR, tla.pipes.MTE3, "S", "MTE3"),
    "mte3-s": (tla.pipes.MTE3, tla.pipes.SCALAR, "MTE3", "S"),
    "mte2-s": (tla.pipes.MTE2, tla.pipes.SCALAR, "MTE2", "S"),
}
EVENT_KINDS = ("auto-sync", "auto-barrier", "rdma-sync", "rdma-barrier", "set", "add", "mte", "udma", "wait")


def event_contract_kernel(kind, direction, event_id, *, cube=False):
    src, dst, _, _ = EVENT_DIRECTIONS[direction]
    transport = SyncTransport(kind.split('-')[0]) if kind not in ('set', 'add', 'wait') else None
    target = tla_dist.barrier_all if kind.endswith('barrier') else tla_dist.sync_all

    @tla.kernel
    def kernel(counter: tla.Tensor, lhs: tla.Tensor, rhs: tla.Tensor, product: tla.Tensor):
        event = tla.flag("user_across_shmem", src, dst, id=event_id)
        if tla.const_expr(cube):
            common.cube_work(lhs, rhs, product)
            with tla.cube():
                tla.set_flag(event)
                tla.wait_flag(event)
        with tla.vector():
            if tla.const_expr(not cube):
                tla.set_flag(event)
            if tla.const_expr(transport is not None):
                target(transport)
            elif tla.const_expr(kind == 'wait'):
                tla_dist.wait_until(counter, 1)
            else:
                tla_dist.signal(counter, 1, peer=0, op=SignalOp.ADD if kind == 'add' else SignalOp.SET)
            if tla.const_expr(not cube):
                tla.wait_flag(event)

    return kernel


def event_args():
    return (slot(), slot(tla.Float16, (16, 16)), slot(tla.Float16, (16, 16)), slot(tla.Float32, (32, 16)))


def compiler_rdma_backend():
    compiler = resolve_tla_dist_compile()
    assert compiler is not None
    return json.loads(Path(str(compiler) + ".json").read_text())["rdma_backend"]


@pytest.mark.parametrize("kind", EVENT_KINDS)
@pytest.mark.parametrize("direction", EVENT_DIRECTIONS)
@pytest.mark.parametrize("event_id", [-1, 0], ids=["automatic", "explicit-zero"])
def test_sync_event_direction_contract(tmp_path, kind, direction, event_id):
    kernel = event_contract_kernel(kind, direction, event_id)
    result = lower(tmp_path, kernel.dump_mlir(type_args=event_args()))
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
def test_aic_event_zero_independent(tmp_path, direction):
    kernel = event_contract_kernel('rdma-sync', direction, 0, cube=True)
    result = lower(tmp_path, kernel.dump_mlir(type_args=event_args()))
    assert result.returncode == 0 and 'mmad' in result.stdout, result.stderr


@pytest.mark.parametrize("kind", EVENT_KINDS)
def test_resource_budget(tmp_path, kind):
    selected = kind.split('-')[0]
    route = {'auto': SyncTransport.AUTO, 'rdma': SyncTransport.RDMA, 'udma': SyncTransport.UDMA}.get(
        selected, SyncTransport.MTE
    )
    case = common.CollectiveCase(
        transport=route,
        op={'set': SignalOp.SET, 'add': SignalOp.ADD}.get(selected),
        ub_bytes=188 * 1024 + 32,
        wait_only=selected == 'wait',
    )
    user = participation_args()
    text = common.participation.dump_mlir(type_args=(*user, case))
    result = lower(tmp_path, text)
    restricted = selected in ('auto', 'rdma', 'set', 'add')
    assert (result.returncode != 0) == restricted, result.stderr
    assert ('188 KiB' in result.stderr) if restricted else 'tla_dist.sync_resource_abi' not in result.stdout


@pytest.mark.parametrize(
    'kind,dtype,index,value,word',
    [('signal', tla.Int32, 2, -1, 'nonnegative'), ('wait_until', tla.Float32, 1, float('nan'), 'NaN')],
)
def test_handwritten_constants(tmp_path, kind, dtype, index, value, word):
    @tla.kernel
    def kernel(counter: tla.Tensor):
        with tla.vector():
            if tla.const_expr(kind == 'signal'):
                tla_dist.signal(counter, 1, peer=0)
            else:
                tla_dist.wait_until(counter, 1.0)

    text = mutate_constant_operand(kernel.dump_mlir(type_args=(slot(dtype),)), 'tla_dist.' + kind, index, value)
    result = lower(tmp_path, text)
    assert result.returncode != 0 and word in result.stderr


def participation_args():
    counter, left, right, result = event_args()
    buffers = counter, slot(tla.UInt8, (1, 4096)), counter, left, right, result
    controls = tuple(tla.Int32(n) for n in (0, 2, 2, 3, 17)) + (tla.Int64(0x123456789ABC), tla.Int32(29))
    return buffers, controls


@pytest.mark.parametrize(
    'dtype,transport,icache',
    [(dtype, SyncTransport.MTE, False) for dtype in DTYPES]
    + [
        (tla.Int32, route, icache)
        for route in (SyncTransport.AUTO, SyncTransport.RDMA, SyncTransport.UDMA)
        for icache in (False, True)
    ],
)
def test_public_api_links(tmp_path, dtype, transport, icache):
    if _execution._find_hivmc_a5() is None:
        pytest.skip('activate the pinned CANN SDK')
    args = (slot(shape=(1, 16)), slot(dtype, (1, 16)), dtype(1), tla.Int32(1), transport, icache)
    artifact = tla_dist.compile(synchronize, *args, cache_dir=tmp_path)
    assert artifact.kernel_binary_path.is_file()
    text = artifact.artifacts.LLVM
    assert not re.search(r'"tla_dist\.', text)
    assert 'tla_dist_sync_all_' + transport.value in text and 'tla_dist_barrier_all_' + transport.value in text
    assert 'tla_dist_wait_' in text and 'tla_dist_signal_i32' in text
    if transport is SyncTransport.UDMA:
        from catccos.tla_dist._sync_runtime import SyncExecutionArgs

        assert isinstance(artifact.execution_args, SyncExecutionArgs)
        mtime = artifact.kernel_binary_path.stat().st_mtime_ns
        _execution._MEMORY_COMPILE_CACHE.clear()
        for _ in range(2):
            cached = tla_dist.compile(synchronize, *args, cache_dir=tmp_path)
            assert isinstance(cached.execution_args, SyncExecutionArgs)
            assert cached.kernel_binary_path.stat().st_mtime_ns == mtime


@pytest.mark.parametrize('mode,native', [('aiv_mte_sync', 'aiv'), ('mix_aiv_1_0', 'mix')])
def test_recycled_ordinary_handle(monkeypatch, mode, native):
    from catccos.tla_dist import _sync_runtime as runtime
    from catlass.base_dsl.runtime import ascend_stream_adapter

    calls = []
    monkeypatch.setattr(runtime, '_INSTALLED', False)
    monkeypatch.setattr(runtime, '_HANDLES', {})
    monkeypatch.setattr(runtime, 'current_context', lambda: 123)
    monkeypatch.setattr(ascend_stream_adapter, 'current_device', lambda: 0)
    monkeypatch.setattr(_execution, 'load_binary', lambda **kw: calls.append(kw) or (1, 7))
    monkeypatch.setattr(_execution, 'launch_kernel', lambda **kw: calls.append('ordinary'))
    runtime.install()
    _execution.load_binary(kernel_mode=mode, entrypoint='logical')
    assert calls[-1] == {'kernel_mode': native, 'entrypoint': 'logical'}
    _execution.load_binary(kernel_mode='aiv', entrypoint='other')
    _execution.launch_kernel(function_handle=7, device_id=0)
    assert calls[-1] == 'ordinary'


def test_manifest_metadata_rejects_stale_or_forged_values():
    from catccos.tla_dist._sync_metadata import SyncKernelRuntimeMetadata, parse_runtime_metadata

    class Masked(str):
        @property
        def __class__(self):
            return str

    good = SyncKernelRuntimeMetadata(
        'logical', kernel_mode='mix_aiv_1_0', collective_transports=('udma',), sync_state_abi=1, sync_state_tail_bytes=8
    ).to_dict()
    for change in (
        {'sync_state_abi': True},
        {'sync_state_tail_bytes': 0},
        {'kernel_mode': 'aiv'},
        {'aiv_subblock_count': 2},
        {'schema_version': 1},
        {'unknown': 1},
        {'collective_transports': [Masked('udma')]},
    ):
        assert str(pytest.raises(ValueError, parse_runtime_metadata, {**good, **change}).value)
