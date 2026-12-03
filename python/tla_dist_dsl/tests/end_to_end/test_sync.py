# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Standalone 4-API acceptance; --list is the shared host/native case catalog."""

import argparse
import ctypes
import fnmatch
import operator
import os
import struct
import sys
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import dataclass, replace
from pathlib import Path

from catccos import tla_dist  # isort: skip
from catlass import tla, core_api
from catlass._mlir import ir
from catlass.base_dsl.op import dsl_user_op
from catccos.tla_dist.params import CompareOp, SignalOp, SyncTransport

try:
    from . import test_remote_copy_udma as rma
except ImportError:
    import test_remote_copy_udma as rma

FORMATS = dict(zip(("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float32"), "bhiqBHIQf"))
DTYPES = {name: getattr(tla, name) for name in FORMATS}
PREDICATES = dict(zip(CompareOp, (operator.eq, operator.ne, operator.gt, operator.ge, operator.lt, operator.le)))
SOURCE = r"""
#include "kernel_operator.h"
#include <cstdint>
template<class T> __aicore__ void slot(uint64_t address, uint64_t bits, uint64_t output) {
    AscendC::GlobalTensor<T> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    union { uint64_t bits; T value; } item;
    item.bits=bits;
    if (!output) target.SetValue(0,item.value);
    AscendC::DataCacheCleanAndInvalid<T,AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(target);
    if (output) {
        item.bits=0;
        item.value=*reinterpret_cast<__gm__ volatile T*>(address);
        __asm__ __volatile__("" ::: "memory");
        AscendC::GlobalTensor<uint64_t> snapshot;
        snapshot.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output));
        snapshot.SetValue(0,item.bits);
        AscendC::DataCacheCleanAndInvalid<uint64_t,AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(snapshot);
    }
    __asm__ __volatile__("" ::: "memory");
}
extern "C" __aicore__ void sync_test_io(uint64_t address,uint64_t bits,uint64_t output,int32_t tag) {
    switch(tag) {
#define SLOT(N,T) case N: slot<T>(address,bits,output); break;
        SLOT(0,int8_t) SLOT(1,int16_t) SLOT(2,int32_t) SLOT(3,int64_t)
        SLOT(4,uint8_t) SLOT(5,uint16_t) SLOT(6,uint32_t) SLOT(7,uint64_t) SLOT(8,float)
#undef SLOT
    }
}
extern "C" __aicore__ void sync_test_delay(int32_t count) {
    for(int i=0;i<count;++i) { __asm__ __volatile__("" ::: "memory"); }
}
extern "C" __aicore__ void sync_test_await_started(uint64_t address) {
    AscendC::GlobalTensor<int32_t> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address));
    do { AscendC::DataCacheCleanAndInvalid<int32_t,AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(target);
    } while (*reinterpret_cast<__gm__ volatile int32_t*>(address)!=1);
}
"""


@dsl_user_op
def _address(ptr, *, loc=None):
    value = core_api._coerce_pointer_arg(ptr).value
    return tla.Int64(
        ir.Operation.create(
            "tla.ptrtoint", operands=[value], results=[ir.IntegerType.get_signless(64)], loc=loc
        ).results[0]
    )


@tla.extern(source=SOURCE, name="sync_test_io")
def io(address: tla.Int64, bits: tla.Int64, output: tla.Int64, tag: tla.Int32) -> None: ...


@tla.extern(source=SOURCE, name="sync_test_delay")
def backend_delay(count: tla.Int32) -> None: ...


@tla.extern(source=SOURCE, name="sync_test_await_started")
def backend_await_started(address: tla.Int64) -> None: ...


@tla.jit
def backend_write(ptr, bits, tag, delay):
    backend_delay(delay)
    io(ptr, bits, tla.Int64(0), tag)


@tla.jit
def backend_observe(ptr, output, tag):
    io(ptr, tla.Int64(0), output, tag)


@tla.jit
def cube_work(lhs: tla.Tensor, rhs: tla.Tensor, result: tla.Tensor):
    l1_ready = tla.flag("sync_cube_l1", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
    l0_ready = tla.flag("sync_cube_l0", tla.pipes.MTE1, tla.pipes.CUBE, id=2)
    product_ready = tla.flag("sync_cube_product", tla.pipes.CUBE, tla.pipes.FIX, id=2)
    stored = tla.flag("sync_cube_stored", tla.pipes.FIX, tla.pipes.MTE2, id=2)
    l1a = tla.allocate(256, tla.Float16, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(256, tla.Float16, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(256, tla.Float16, tla.AddressSpace.l0a, 512)
    l0b = tla.allocate(256, tla.Float16, tla.AddressSpace.l0b, 512)
    l0c = tla.allocate(256, tla.Float32, tla.AddressSpace.l0c, 1024)
    with tla.cube():
        out = tla.tile_view(result, tla.make_shape(16, 16), tla.make_coord(tla.arch.block_idx(), 0))
        a = tla.make_tensor_like(l1a, lhs, tla.arch.zN)
        b = tla.make_tensor_like(l1b, rhs, tla.arch.zN)
        tla.copy(a, lhs)
        tla.copy(b, rhs)
        tla.set_flag(l1_ready)
        tla.wait_flag(l1_ready)
        a0 = tla.make_tensor_like(l0a, a, tla.arch.zN)
        b0 = tla.make_tensor_like(l0b, b, tla.arch.nZ)
        c0 = tla.make_tensor_like(l0c, out, tla.arch.L0Clayout)
        tla.copy(a0, a)
        tla.copy(b0, b)
        tla.set_flag(l0_ready)
        tla.wait_flag(l0_ready)
        tla.mmad(c0, a0, b0, init_c=True)
        tla.set_flag(product_ready)
        tla.wait_flag(product_ready)
        tla.copy(out, c0)
        tla.set_flag(stored)
        tla.wait_flag(stored)


@dataclass(frozen=True)
class WaitCase:
    dtype: str
    cmp: CompareOp = CompareOp.EQ
    threshold: int | float = 0
    rank1: bool = False
    column: bool = False


@tla.kernel
def typed_wait(buffers, controls, case: tla.Constexpr[WaitCase]):
    counter, observed, started = buffers
    rank, peer, index, bits, delayed = controls
    if tla.const_expr(case.rank1):
        selected = tla.tile_view(counter, tla.make_shape(1), tla.make_coord(index))
    elif tla.const_expr(case.column):
        selected = tla.tile_view(counter, tla.make_shape(1, 1), tla.make_coord(index, 0))
    else:
        selected = tla.tile_view(counter, tla.make_shape(1, 1), tla.make_coord(0, index))
    with tla.vector():
        if rank == 0:
            if delayed > 0:
                backend_await_started(_address(started.ptr))
                backend_delay(1000000)
                remote = tla_dist.shmem_ptr(counter.ptr + index, peer)
                backend_write(_address(remote), bits, tuple(DTYPES).index(case.dtype), 0)
        else:
            if delayed > 0:
                remote = tla_dist.shmem_ptr(started.ptr, peer)
                backend_write(_address(remote), tla.Int64(1), 2, 0)
            tla_dist.wait_until(selected, case.threshold, cmp=case.cmp)
            backend_observe(_address(counter.ptr + index), _address(observed.ptr), tuple(DTYPES).index(case.dtype))


@dataclass(frozen=True)
class CollectiveCase:
    mixed: bool = False
    icache: bool = False
    transport: SyncTransport = SyncTransport.UDMA
    revision: int = 0
    ratio: int = 2
    interleave: bool = False
    op: SignalOp | None = None
    multi_set: bool = False
    ub_bytes: int = 0
    dynamic: bool = False
    wait_only: bool = False


@tla.kernel
def participation(buffers, controls, case: tla.Constexpr[CollectiveCase]):
    flags, observed, done, lhs, rhs, cube_result = buffers
    rank, world, writers, iterations, first, wide, last = controls
    if tla.const_expr(case.ub_bytes > 0):
        if tla.const_expr(case.dynamic):
            pointer = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=32)
        else:
            pointer = tla.allocate(case.ub_bytes // 4, tla.Int32, tla.AddressSpace.ub, 32)
        storage = tla.make_tensor(
            pointer,
            tla.make_layout(
                tla.make_shape(1, case.ub_bytes // 4),
                tla.make_stride(case.ub_bytes // 4, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
    if tla.const_expr(case.mixed):
        cube_work(lhs, rhs, cube_result)
        with tla.cube():
            if tla.arch.block_idx() == 0:
                backend_await_started(_address(done.ptr))
    with tla.vector():
        if tla.const_expr(case.icache):
            tla.arch.icache_prefetch(2)
        if tla.const_expr(case.mixed):
            flat = tla.arch.block_idx() * case.ratio + tla.arch.sub_block_idx()
        else:
            flat = tla.arch.block_idx()
        if tla.const_expr(case.ub_bytes > 0):
            storage[0, 0] = tla.Int32(17)
            storage[0, case.ub_bytes // 4 - 1] = tla.Int32(29)
        # A real IR change makes the second binary independent of the first.
        backend_delay(case.revision)
        for iteration in tla.range(iterations):
            if rank == world - 1 and flat == writers - 1:
                backend_delay(100000)
            value = (rank + 1) * 1000000 + (iteration + 1) * 100 + flat
            if tla.const_expr(case.op is None):
                backend_write(_address(flags.ptr + flat * 16), tla.Int64(value), 2, 0)
            else:
                slot = tla.tile_view(flags, tla.make_shape(1, 1), tla.make_coord(0, flat * 16 if case.multi_set else 0))
                if tla.const_expr(case.multi_set or case.op is SignalOp.ADD):
                    mark = tla.Int32(3 + iteration + (flat if case.multi_set else 0))
                    tla_dist.signal(slot, 3 if case.op is SignalOp.ADD else mark, peer=(rank + 1) % world, op=case.op)
                elif flat == 0:
                    tla_dist.signal(slot, tla.Int32(3 + iteration), peer=(rank + 1) % world, op=case.op)
            if tla.const_expr(case.wait_only):
                local = tla.tile_view(flags, tla.make_shape(1, 1), tla.make_coord(0, flat * 16))
                tla_dist.wait_until(local, tla.Int32(value))
            elif tla.const_expr(case.op is None):
                tla_dist.sync_all(case.transport)
            if tla.const_expr(case.op is not None):
                expected = tla.Int32(
                    3 * writers * (iteration + 1)
                    if case.op is SignalOp.ADD
                    else 3 + iteration + (flat if case.multi_set else 0)
                )
                tla_dist.wait_until(slot, expected)
                # Word4 records this local wait before any WORLD rendezvous.
                snapshot_offset = ((iteration * world + rank) * writers + flat) * 64 + 32
                backend_observe(
                    _address(flags.ptr + (flat * 16 if case.multi_set else 0)),
                    _address(observed.ptr + snapshot_offset),
                    2,
                )
                tla_dist.sync_all(case.transport)
            for peer in tla.range(world):
                remote = tla_dist.shmem_ptr(flags.ptr + flat * 16, peer)
                offset = ((iteration * world + peer) * writers + flat) * 64
                backend_observe(_address(remote), _address(observed.ptr + offset), 2)
            # Do not let a fast next iteration overwrite the snapshot oracle.
            if tla.const_expr(not case.wait_only):
                tla_dist.barrier_all(case.transport)
            if tla.const_expr(case.interleave):
                tla_dist.sync_all(SyncTransport.MTE)
                tla_dist.sync_all(SyncTransport.AUTO)
        # The actual C++ pass appends its hidden i64 after these interleaved
        # user scalars. Snapshot them independently of the state pointer.
        backend_write(_address(observed.ptr + flat * 64 + 8), tla.Int64(first), 7, 0)
        backend_write(_address(observed.ptr + flat * 64 + 16), wide, 7, 0)
        backend_write(_address(observed.ptr + flat * 64 + 24), tla.Int64(last), 7, 0)
        if tla.const_expr(case.ub_bytes > 0):
            backend_write(_address(observed.ptr + flat * 64 + 40), tla.Int64(storage[0, 0]), 7, 0)
            backend_write(_address(observed.ptr + flat * 64 + 48), tla.Int64(storage[0, case.ub_bytes // 4 - 1]), 7, 0)
        if flat == 0:
            backend_write(_address(done.ptr), tla.Int64(1), 2, 0)


# Reuse one implementation body; the pinned decorator controls the true ABI
# ratio without a dummy Cube function or duplicated algorithm.
participation_1_1 = tla.kernel(core_ratio=tla.arch.C1V1)(participation.fn)


@dataclass(frozen=True)
class CompletionCase(rma.MultiSubmitRemoteCase):
    engine: str = "udma"
    transport: SyncTransport = SyncTransport.UDMA
    interlock: bool = False


@tla.jit
def submit(dst, source, peer, scratch, case: tla.Constexpr[CompletionCase], qp: tla.Constexpr[int] = 0):
    params = tla_dist.params.CopyParams(
        mode=case.mode, transport=case.engine, wqe_pipe="s" if case.engine == "udma" else None, qp_idx=qp
    )
    tla_dist.remote_copy(
        dst,
        source,
        params,
        peer=peer,
        ub_tensor=scratch if case.engine == "mte" else None,
        event_id=2 if case.engine == "mte" else None,
    )


@tla.kernel
def completion(buffers, peer: tla.Int32, case: tla.Constexpr[CompletionCase]):
    payload, source, seen, work_in, work_out, work_seen, lhs, rhs, product = buffers
    scratch, work = rma.observation_buffer(case), rma.observation_buffer(case)
    loaded = tla.flag("completion_read", tla.pipes.MTE2, tla.pipes.MTE3, id=1)
    stored = tla.flag("completion_store", tla.pipes.MTE3, tla.pipes.MTE2, id=1)
    acquire = tla.flag("completion_acquire", tla.pipes.SCALAR, tla.pipes.MTE2, id=1)
    layout = tla.make_layout(tla.make_shape(1, 13), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor)
    if tla.const_expr(case.mixed_kernel):
        cube_work(lhs, rhs, product)
    with tla.vector():
        if tla.const_expr(case.mixed_kernel):
            flat = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        else:
            flat = tla.arch.block_idx()
        target = tla.make_tensor(payload.ptr + 32, layout)
        src = tla.make_tensor(source.ptr + 32, layout)
        output = tla.make_tensor(seen.ptr + 32, layout)
        if tla.const_expr(case.interlock):
            second = tla.make_tensor(payload.ptr + 64, layout)
            second_source = tla.make_tensor(source.ptr + 64, layout)
            extra = tla.make_tensor(seen.ptr + 64, layout)
            if flat == 1:
                submit(second, second_source, peer, scratch, case, 1)
                tla_dist.quiet(tla_dist.params.CopyParams(transport="udma", qp_idx=1), peer=peer)
            tla_dist.sync_all(case.transport)
            if flat == 1:
                tla.set_flag(acquire)
                tla.wait_flag(acquire)
                rma.observe_batch(second, extra, scratch, loaded, stored, 0, case)
        if flat == 0:
            submit(target, src, peer, scratch, case)
        local_source = tla.tile_view(work_in, tla.make_shape(1, 13), tla.make_coord(flat, 0))
        local_target = tla.tile_view(work_out, tla.make_shape(1, 13), tla.make_coord(flat, 0))
        local_seen = tla.tile_view(work_seen, tla.make_shape(1, 13), tla.make_coord(flat, 0))
        tla.copy(work, local_source)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        tla.copy(local_target, work)
        tla_dist.barrier_all(case.transport)
        if flat == 0:
            for column in tla.range(13):
                backend_write(_address(src.ptr + column), tla.Int64(0xC5000000), 8, 0)
        tla.set_flag(acquire)
        tla.wait_flag(acquire)
        rma.observe_batch(local_target, local_seen, work, loaded, stored, 0, case)
        if flat == 0:
            rma.observe_batch(target, output, scratch, loaded, stored, 0, case)


def _view(tensor, *, column=False):
    return tla_dist.from_dlpack(tensor, layout_tag=tla.arch.ColumnMajor if column else tla.arch.RowMajor)


def _padded_view(root):
    # Compact zero-copy storage at offset8; kernels select logical tiles, pitch32.
    window = root.view(-1)[8:]
    assert window.storage_offset() == root.storage_offset() + 8
    assert window.untyped_storage().data_ptr() == root.untyped_storage().data_ptr()
    return _view(window)


def _cube_inputs(runtime, blocks):
    torch = runtime.torch
    left = torch.ones((16, 16), dtype=torch.float16, device=f"npu:{os.environ['LOCAL_RANK']}")
    return left, left.clone(), torch.full((blocks * 16, 16), -1, dtype=torch.float32, device=left.device)


def _check_cube(runtime, result):
    runtime.assert_equal(result, runtime.torch.full(tuple(result.shape), 16, dtype=runtime.torch.float32))


def _compile(runtime, kernel, args, *, mixed=False):
    directory = os.environ.get("VQR_SYNC_EVIDENCE_DIR")
    if directory:
        runtime.cache_dir = Path(directory) / f"rank{runtime.rank}"
        runtime.cache_dir.mkdir(parents=True, exist_ok=True)
    return tla_dist.compile(kernel, *args, arch_scope="aic.c310" if mixed else "aiv.c310", cache_dir=runtime.cache_dir)


def _launch(runtime, artifact, args, blocks, *, ub=None):
    runtime.torch.npu.synchronize()
    runtime.shmem.barrier_all()
    artifact(*args, block_num=blocks, **({"ub": ub} if ub is not None else {}))
    runtime.torch.npu.synchronize()
    runtime.shmem.barrier_all()


def _record(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def check(runtime, condition, message):
    runtime.check_errors(None if condition else message)


def run_completion(runtime, case):
    torch, sentinel = runtime.torch, -1024.0
    with runtime.allocations() as allocate:
        payload, source = (allocate((4, 32), torch.float32) for _ in range(2))
        payload.fill_(sentinel)
        source_cpu = torch.full((4, 32), sentinel, dtype=torch.float32)
        expected = source_cpu.clone()
        for slot in range(1, 3 if case.interlock else 2):
            values = torch.arange(13, dtype=torch.float32) + slot * 64
            source_cpu[slot, 8:21] = values + runtime.rank * 256
            expected[slot, 8:21] = values + (1 - runtime.rank) * 256
        source.copy_(source_cpu)
        seen = torch.full_like(source, sentinel)
        writers = 4 if case.mixed_kernel else 2
        work_cpu = torch.arange((writers + 2) * 16, dtype=torch.float32).reshape(writers + 2, 16)
        work_in = work_cpu.to(payload.device)
        work_out, work_seen = (torch.full_like(work_in, sentinel) for _ in range(2))
        lhs, rhs, product = _cube_inputs(runtime, 2)
        buffers = (
            tuple(_padded_view(t) for t in (payload, source, seen))
            + tuple(_view(t[1:-1]) for t in (work_in, work_out, work_seen))
            + tuple(_view(t) for t in (lhs, rhs, product))
        )
        user = buffers, tla.Int32(1 - runtime.rank)
        artifact = _compile(runtime, completion, (*user, case), mixed=case.mixed_kernel)
        _launch(runtime, artifact, user, 2)
        runtime.assert_equal(payload, expected)
        runtime.assert_equal(seen, expected)
        source_cpu[1, 8:21] = -2048.0
        runtime.assert_equal(source, source_cpu)
        expected_work = torch.full(tuple(work_cpu.shape), sentinel, dtype=torch.float32)
        expected_work[1:-1, :13] = work_cpu[1:-1, :13]
        runtime.assert_equal(work_in, work_cpu)
        runtime.assert_equal(work_out, expected_work)
        runtime.assert_equal(work_seen, expected_work)
        if case.mixed_kernel:
            _check_cube(runtime, product)
    return 1


def run_wait(runtime, case, ready=False):
    torch = runtime.torch
    fmt = FORMATS[case.dtype]
    width = struct.calcsize(fmt)
    predicate = PREDICATES[case.cmp]
    threshold = case.threshold
    sign = -1 if case.cmp in (CompareOp.LT, CompareOp.LE) else 1
    target = threshold if case.cmp in (CompareOp.EQ, CompareOp.GE, CompareOp.LE) else threshold + sign
    initial = threshold + 1 if case.cmp in (CompareOp.EQ, CompareOp.LT, CompareOp.LE) else threshold - 1
    if case.cmp is CompareOp.NE:
        initial = threshold
    if ready and case.cmp in (CompareOp.GE, CompareOp.LE):
        target += sign
    initial = target if ready else initial
    assert predicate(initial, threshold) is ready and predicate(target, threshold)
    with runtime.allocations() as allocate:
        raw = allocate((1, 256), torch.uint8)
        started = allocate((1, 16), torch.int32)
        expected = bytearray([0xA5] * 256)
        expected[7 * width : 8 * width] = struct.pack('<' + fmt, initial)
        raw.copy_(torch.tensor(list(expected), dtype=torch.uint8).reshape(1, -1))
        started.zero_()
        dtype = getattr(torch, 'float32' if case.dtype == 'Float32' else case.dtype.lower())
        counter = raw.view(dtype)[:, 4:]
        if case.rank1:
            counter = counter.reshape(-1)
        elif case.column:
            counter = counter.T
        observed = torch.full((1, 64), 0x5A, dtype=torch.uint8, device=raw.device)
        bits = int.from_bytes(struct.pack('<' + fmt, target), 'little', signed=False)
        controls = tuple(tla.Int32(n) for n in (runtime.rank, 1 - runtime.rank, 3)) + (
            tla.Int64(bits if bits < 2**63 else bits - 2**64),
            tla.Int32(not ready),
        )
        user = ((_view(counter, column=case.column), _view(observed), _view(started)), controls)
        artifact = _compile(runtime, typed_wait, (*user, case))
        _launch(runtime, artifact, user, 1)
        snapshot = bytearray([0x5A] * 64)
        if runtime.rank == 1:
            expected[7 * width : 8 * width] = struct.pack('<' + fmt, target)
            snapshot[:8] = struct.pack('<' + fmt, target).ljust(8, b'\0')
            actual = struct.unpack('<' + fmt, bytes(observed.cpu().reshape(-1).tolist())[:width])[0]
            check(runtime, predicate(actual, threshold), f'early wait return: {actual} {case.cmp.name} {threshold}')
        else:
            runtime.check_errors(None)
        check(runtime, bytes(raw.cpu().reshape(-1).tolist()) == expected, 'typed writer/offset/guards')
        check(runtime, bytes(observed.cpu().reshape(-1).tolist()) == snapshot, 'immediate typed snapshot/guards')
    return 1


def _arena_copy(runtime, *, write=None):
    arena = runtime.shmem._sync_arena
    size = int(arena.owner.length)
    import acl

    def copy(dst, source, kind):
        status = acl.rt.memcpy(dst, size, source, size, kind)
        if status:
            raise RuntimeError(f"arena copy kind={kind} status={status}")

    data = (ctypes.c_uint8 * size)()
    copy(ctypes.addressof(data), int(arena.owner.addr), 2)
    content = bytearray(data)
    padding = arena.address - int(arena.owner.addr)
    if write is not None:
        for line in range(arena.rounds + 1):
            struct.pack_into('<Q', content, padding + line * 64, write)
        source = (ctypes.c_uint8 * size).from_buffer_copy(content)
        copy(int(arena.owner.addr), ctypes.addressof(source), 1)
    return arena, content, padding


def reject_inactive_state(runtime, artifact, user):
    from catccos.tla_dist import _sync_state as state

    original = runtime.shmem._sync_arena
    changes = ({'generation': 0}, {'world_size': original.world_size + 1}, {'address': original.address + 64})
    owner = original.owner
    fields = {}
    for name in ('addr', 'length', 'owned', 'instance_id', 'mem_type', 'release_called'):
        fields[name] = getattr(owner, name)
    changes += tuple(
        {'owner': SimpleNamespace(**{**fields, **change})}
        for change in ({'owned': False}, {'length': 1}, {'release_called': True})
    )
    try:
        for change in (*changes, None):
            broken = replace(original, **change) if change is not None else None
            runtime.shmem._sync_arena = broken
            with state._LOCK:
                state._ARENAS[original.key] = broken
            try:
                artifact(*user, block_num=2)
            except RuntimeError as error:
                assert 'active CATCCOS' in str(error)
            else:
                raise AssertionError('inactive/bad arena reached device launch')
    finally:
        runtime.shmem._sync_arena = original
        with state._LOCK:
            state._ARENAS[original.key] = original


def reject_loaded_context(runtime, artifact, user, blocks):
    from catccos.tla_dist import _sync_state, compiler
    from catlass.execution import TlaUnsupportedAbiError

    executor, payload = artifact._get_executor(), artifact.execution_args.generate_launch_payload(user)
    import acl

    old = _sync_state.current_context()
    context, status = acl.rt.create_context(runtime.shmem.device_id)
    if status or not context:
        raise RuntimeError(f'create ACL context failed: status={status}')
    try:
        status = acl.rt.set_context(context)
        if status:
            raise RuntimeError(f'set ACL test context failed: status={status}')
        try:
            compiler._execution.launch_kernel(
                function_handle=executor.function_handle,
                device_id=executor.device,
                stream=0,
                block_num=blocks,
                payload=payload,
            )
        except TlaUnsupportedAbiError as error:
            assert 'another ACL context' in str(error)
        else:
            raise AssertionError('old collective handle accepted another context')
    finally:
        try:
            status = acl.rt.set_context(old)
            if status:
                raise RuntimeError(f'restore ACL context failed: status={status}')
        finally:
            status = acl.rt.destroy_context(context)
            if status:
                raise RuntimeError(f'destroy ACL context failed: status={status}')


def run_participation(runtime, case, lifecycle=False, seed=None, resident=False):
    from catccos.tla_dist import _sync_state, compiler
    from catccos.tla_dist._sync_runtime import resident_block_limit

    torch = runtime.torch
    blocks = (
        resident_block_limit(int(os.environ['LOCAL_RANK']), ratio=case.ratio if case.mixed else 0) if resident else 2
    )
    writers, iterations = blocks * (case.ratio if case.mixed else 1), 3
    with runtime.allocations() as allocate:
        flag = allocate((1, (writers + 2) * 16), torch.int32)
        guard = allocate((1, 64), torch.uint8)
        guard.fill_(0x6D)
        root = torch.empty(
            (1, iterations * runtime.world_size * writers * 64 + 128), dtype=torch.uint8, device=flag.device
        )
        done = torch.zeros((1, 16), dtype=torch.int32, device=flag.device)
        lhs, rhs, result = _cube_inputs(runtime, blocks)
        buffers = tuple(_view(t) for t in (flag[:, 16:], root[:, 64:-64], done, lhs, rhs, result))
        controls = tuple(tla.Int32(n) for n in (runtime.rank, runtime.world_size, writers, iterations, 17)) + (
            tla.Int64(0x123456789ABC),
            tla.Int32(29),
        )
        user = buffers, controls
        phases = ('fresh', 'memory', 'disk', 'other', 'rebind') if lifecycle else ('fresh',)
        original = runtime.shmem._sync_arena
        if lifecycle:
            from catccos.tla_dist._sync_state import ensure_available

            try:
                ensure_available(runtime.shmem.device_id)
            except RuntimeError as error:
                assert 'already owns' in str(error)
            else:
                raise AssertionError('duplicate initialization was not rejected')
        first, replacement, inactive = None, None, None
        try:
            if seed is not None:
                _, seeded, _ = _arena_copy(runtime, write=seed)
                _, readback, _ = _arena_copy(runtime)
                check(runtime, readback == seeded, 'epoch seed readback')
            for phase in phases:
                if phase == 'disk':
                    compiler._execution._MEMORY_COMPILE_CACHE.clear()
                selected = replace(case, revision=1000) if phase == 'other' else case
                kernel = participation_1_1 if case.mixed and case.ratio == 1 else participation
                if phase == 'rebind':
                    import shmem

                    inactive_arena, inactive, inactive_padding = _arena_copy(runtime)
                    if (
                        inactive_arena is not original
                        or len(inactive) != int(original.owner.length)
                        or inactive_padding != original.address - int(original.owner.addr)
                    ):
                        raise RuntimeError('inactive arena snapshot identity/length/padding mismatch')
                    _sync_state.withdraw(original)
                    replacement = _sync_state.allocate(runtime.shmem, shmem)
                    runtime.shmem._sync_arena = replacement
                    assert runtime.shmem._sync_arena.address != original.address
                    artifact = first
                else:
                    before_files = {p: p.stat().st_mtime_ns for p in runtime.cache_dir.rglob('*') if p.is_file()}
                    artifact = _compile(runtime, kernel, (*user, selected), mixed=case.mixed)
                    if phase in ('memory', 'disk'):
                        check(
                            runtime,
                            before_files
                            == {p: p.stat().st_mtime_ns for p in runtime.cache_dir.rglob('*') if p.is_file()},
                            'cache hit recompiled',
                        )
                first = first or artifact
                if lifecycle and phase == 'fresh':
                    reject_inactive_state(runtime, artifact, user)
                arena, before, padding = _arena_copy(runtime)
                if (
                    arena is not runtime.shmem._sync_arena
                    or len(before) != int(arena.owner.length)
                    or padding != arena.address - int(arena.owner.addr)
                ):
                    raise RuntimeError(f'arena snapshot identity/length/padding mismatch before phase {phase}')
                flag.fill_(-17)
                flag[:, 16 : (writers + 1) * 16 : 16] = 0
                root.fill_(0x5A)
                done.zero_()
                if resident:
                    import acl

                    original_launch = acl.rt.launch_kernel_with_host_args

                    def launch(*args):
                        expected = [] if artifact.kernel_mode == 'aiv_mte_sync' else [{'id': 1, 'value': 1}]
                        assert args[3] == expected
                        return original_launch(*args)

                    with patch.object(acl.rt, 'launch_kernel_with_host_args', launch):
                        _launch(runtime, artifact, user, blocks)
                    reject_loaded_context(runtime, artifact, user, blocks)
                else:
                    _launch(runtime, artifact, user, blocks, ub=case.ub_bytes if case.dynamic else None)
                _, after, _ = _arena_copy(runtime)
                expected_arena = bytearray(before)
                if case.transport is SyncTransport.UDMA:
                    epoch = struct.unpack_from('<Q', before, padding)[0] + iterations * 2
                    for line in range(arena.rounds + 1):
                        struct.pack_into('<Q', expected_arena, padding + line * 64, epoch)
                check(runtime, after == expected_arena, 'epoch/round slots/padding')
                # Independent CPU broadcast model; each writer owns eight i64 words.
                wanted = torch.full((1, root.numel() // 8), 0x5A5A5A5A5A5A5A5A, dtype=torch.int64)
                frame = wanted[:, 8:-8].reshape(iterations, runtime.world_size, writers, 8)
                frame[..., 0] = (
                    (torch.arange(runtime.world_size) + 1)[None, :, None] * 1000000
                    + (torch.arange(iterations) + 1)[:, None, None] * 100
                    + torch.arange(writers)
                )
                if case.op is not None:
                    signal = torch.arange(writers) + 3 if case.multi_set else torch.zeros(writers, dtype=torch.int64)
                    if not case.multi_set:
                        signal[0] = 3 * (writers if case.op is SignalOp.ADD else 1)
                    epochs = (torch.arange(iterations) + 1)[:, None, None]
                    if case.op is SignalOp.ADD:
                        frame[..., 0] = epochs * signal
                    else:
                        mask = torch.ones(writers) if case.multi_set else (torch.arange(writers) == 0)
                        frame[..., 0] = signal + (epochs - 1) * mask
                    local = frame[:, runtime.rank, :, 0] if case.multi_set else frame[:, runtime.rank, :1, 0]
                    frame[:, runtime.rank, :, 4] = local.clone()
                for column, value in ((1, 17), (2, 0x123456789ABC), (3, 29)):
                    frame[0, 0, :, column] = value
                if case.ub_bytes:
                    frame[0, 0, :, 5:7] = torch.tensor([17, 29])
                runtime.assert_equal(root.view(torch.int64), wanted)
                wanted_flags = torch.full(tuple(flag.shape), -17, dtype=torch.int32)
                wanted_flags[0, 16 : (writers + 1) * 16 : 16] = frame[-1, runtime.rank, :, 0]
                if case.op is SignalOp.SET:
                    check(
                        runtime,
                        flag.cpu()[:, :16].equal(wanted_flags[:, :16])
                        and flag.cpu()[:, -16:].equal(wanted_flags[:, -16:]),
                        'SET outer guards',
                    )
                else:
                    runtime.assert_equal(flag, wanted_flags)
                runtime.assert_equal(guard, torch.full((1, 64), 0x6D, dtype=torch.uint8))
                check(runtime, done.cpu()[0, 0].item() == 1, 'AIV did not release independent AIC waiter')
                if case.mixed:
                    _check_cube(runtime, result)
                if case.dynamic:
                    from catlass.execution import TlaExecutionError

                    try:
                        artifact(*user, block_num=blocks, ub=artifact.max_ub_bytes + 32)
                    except TlaExecutionError as error:
                        check(runtime, 'limit' in str(error) or 'exceed' in str(error), 'wrong UB rejection')
                    else:
                        raise AssertionError('over-budget UB accepted')
                if resident:
                    from catlass.execution import TlaUnsupportedAbiError

                    for invalid in (0, True, blocks + 1):
                        try:
                            artifact(*user, block_num=invalid)
                        except TlaUnsupportedAbiError:
                            continue
                        raise AssertionError('invalid residency accepted')
        finally:
            if replacement is not None:
                import shmem

                _sync_state.withdraw(replacement)
                runtime.shmem._sync_arena = original
                with _sync_state._LOCK:
                    _sync_state._ARENAS[original.key] = original
                try:
                    _, unchanged, _ = _arena_copy(runtime)
                    check(runtime, unchanged == inactive, 'cached artifact modified the inactive old arena')
                finally:
                    shmem.core.free(replacement.owner)
    return len(phases)


def manifest(transport='mte'):
    if transport == 'mte':
        for index, (dtype, scalar) in enumerate(DTYPES.items()):
            threshold = 2 ** (scalar.width - 1) if dtype.startswith('UInt') else 0
            for cmp in CompareOp:
                yield (
                    f'wait/{dtype}/{cmp.name}',
                    ('wait', WaitCase(dtype, cmp, threshold, index % 2 == 0, index % 2 == 1)),
                )
            boundary = (
                2**scalar.width - 1
                if dtype.startswith('UInt')
                else (-(2 ** (scalar.width - 1)) if dtype.startswith('Int') else float('inf'))
            )
            yield f'boundary/{dtype}', ('wait', WaitCase(dtype, threshold=boundary), True)
        for cmp in (CompareOp.GE, CompareOp.LE):
            yield f'ready/{cmp.name}', ('wait', WaitCase('Int32', cmp), True)
        for op, multi in ((SignalOp.SET, False), (SignalOp.ADD, False), (SignalOp.SET, True)):
            yield (
                f'signal/{op.value}/{multi}',
                ('participation', CollectiveCase(transport=SyncTransport.MTE, op=op, multi_set=multi)),
            )
        for route in (SyncTransport.AUTO, SyncTransport.MTE):
            for dynamic in (False, True):
                size = 188 * 1024 + (32 if route is SyncTransport.MTE else 0)
                yield (
                    f'resource/{route.value}/{dynamic}',
                    ('participation', CollectiveCase(transport=route, ub_bytes=size, dynamic=dynamic)),
                )
    for route in (SyncTransport.AUTO, SyncTransport.MTE) if transport == 'mte' else (SyncTransport.UDMA,):
        for mixed, ratio, icache in ((False, 1, False), (True, 1, False), (True, 2, True)):
            if route is SyncTransport.AUTO and mixed:
                continue
            yield (
                f'collective/{route.value}/{ratio if mixed else 0}',
                ('participation', CollectiveCase(mixed, icache, route, ratio=ratio)),
            )
    if transport == 'udma':
        yield 'collective/udma/aiv-icache', ('participation', CollectiveCase(icache=True))
        yield 'collective/udma/mix2-normal', ('participation', CollectiveCase(mixed=True))
        yield 'collective/interleave', ('participation', CollectiveCase(interleave=True))
        yield 'lifecycle/cache-arena', ('participation', CollectiveCase(), True)
    else:
        for ratio in (0, 1, 2):
            yield (
                f'resident/{ratio}',
                (
                    'participation',
                    CollectiveCase(ratio > 0, False, SyncTransport.MTE, ratio=ratio or 1),
                    False,
                    None,
                    True,
                ),
            )

    if os.environ.get('WORLD_SIZE', '2') == '2':
        routes = (
            (('mte', SyncTransport.MTE), ('mte', SyncTransport.AUTO))
            if transport == 'mte'
            else (('udma', SyncTransport.UDMA), ('udma', SyncTransport.AUTO))
        )
        for engine, route in routes:
            for mode in ('get', 'put'):
                case = CompletionCase(1, 13, mode, "s", engine=engine, transport=route, count=1, rounds=1)
                yield f'completion/{route.value}/{engine}/{mode}', ('completion', case)
                if route is not SyncTransport.AUTO and mode == 'get':
                    yield f'completion/{route.value}/mixed', ('completion', replace(case, mixed_kernel=True))
                if engine == 'udma' and route is SyncTransport.UDMA:
                    yield f'completion/udma/interlock/{mode}', ('completion', replace(case, interlock=True))

    if transport == 'udma':
        for seed in (2**63 - 3, 2**64 - 7):
            yield f'epoch/{seed}', ('participation', CollectiveCase(), False, seed)


def main(default_transport='mte'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--case', default='*')
    parser.add_argument('--transport', choices=('mte', 'udma'), default=default_transport)
    args = parser.parse_args()
    cases = [
        (name, item)
        for name, item in manifest(args.transport)
        if fnmatch.fnmatch(name, args.case) and (os.environ.get('WORLD_SIZE', '2') == '2' or item[0] == 'participation')
    ]
    if not cases:
        parser.error('no matching cases')
    if args.list:
        for name, _ in cases:
            print(name)
        return 0
    from test_remote_copy_mte import initialized_runtime as mte_runtime
    from test_remote_copy_udma import initialized_runtime as udma_runtime

    with mte_runtime() if args.transport == 'mte' else udma_runtime() as runtime:
        arena_owner = runtime.shmem._sync_arena.owner
        for name, (kind, *values) in cases:
            if runtime.rank == 0:
                _record(f'RUN {name}')
            runner = {'wait': run_wait, 'participation': run_participation, 'completion': run_completion}[kind]
            launches = runner(runtime, *values)
            _record(f'DEVICE_PASS {name} rank={runtime.rank} launches={launches}')
            runtime.dist.barrier()
            if runtime.rank == 0:
                _record(f'PASS {name}')
    from catccos.tla_dist._sync_state import lookup

    assert arena_owner.release_called
    try:
        lookup()
    except RuntimeError:
        pass
    else:
        raise AssertionError('finalized arena remained active')
    if runtime.rank == 0:
        _record(f'{len(cases)} passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
