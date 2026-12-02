# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Local UDMA acceptance for default completion, order and QP ownership.

Requires matching SHMEM UDMA with relay OFF and qp_num=2. Payloads use UDMA;
P3 reuses the completed-UDMA/MTE-notification protocol, without UDMA signal.
Set VQR_SYNC_EVIDENCE_DIR to retain the exact device cache and launch records.
"""

import argparse
import ctypes
import fnmatch
import os
import struct
from dataclasses import dataclass, replace

from catccos import tla_dist  # isort: skip
from catlass import tla

from catccos.tla_dist.params import SyncTransport

try:
    from . import test_sync as common
except ImportError:
    import test_sync as common


@dataclass(frozen=True)
class NetworkCase:
    action: str
    mixed: bool = False
    mode: str = "put"
    transport: SyncTransport = SyncTransport.UDMA
    engine: str = "udma"


@tla.jit
def scope_point(transport: tla.Constexpr[SyncTransport], kind: tla.Constexpr[str]):
    with tla.vector():
        if tla.const_expr(kind == "sync"):
            tla_dist.sync_all(transport)
        else:
            tla_dist.barrier_all(transport)


@tla.jit
def submit(dst, src, params, peer, scratch, engine: tla.Constexpr[str]):
    if tla.const_expr(engine == "mte"):
        tla_dist.remote_copy(dst, src, params, peer=peer, ub_tensor=scratch, event_id=2)
    else:
        tla_dist.remote_copy(dst, src, params, peer=peer)


@tla.jit
def observe_tile(dst: tla.Tensor, source: tla.Tensor, scratch: tla.Tensor, loaded, completed):
    tla.copy(scratch, source)
    tla.set_flag(loaded)
    tla.wait_flag(loaded)
    tla.copy(dst, scratch)
    tla.set_flag(completed)
    tla.wait_flag(completed)


@tla.kernel
def network(
    dst: tla.Tensor,
    source: tla.Tensor,
    observed: tla.Tensor,
    work_source: tla.Tensor,
    work_dst: tla.Tensor,
    work_seen: tla.Tensor,
    control: tla.Tensor,
    control_source: tla.Tensor,
    lhs: tla.Tensor,
    rhs: tla.Tensor,
    cube_result: tla.Tensor,
    peer: tla.Int32,
    case: tla.Constexpr[NetworkCase],
):
    scratch = tla.make_tensor(
        tla.allocate(5 * 16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(5, 16),
            tla.make_stride(16, 1),
            origin_shape=tla.make_shape(5, 13),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    work = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(1, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor),
    )
    loaded = tla.flag("network_read", tla.pipes.MTE2, tla.pipes.MTE3, id=2)
    completed = tla.flag("network_store", tla.pipes.MTE3, tla.pipes.MTE2, id=2)
    work_loaded = tla.flag("network_work_read", tla.pipes.MTE2, tla.pipes.MTE3, id=3)
    work_completed = tla.flag("network_work_store", tla.pipes.MTE3, tla.pipes.MTE2, id=3)
    layout = tla.make_layout(tla.make_shape(5, 13), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor)
    target = tla.make_tensor(dst.ptr + 32, layout)
    src = tla.make_tensor(source.ptr + 32, layout)
    out = tla.make_tensor(observed.ptr + 32, layout)
    target1 = tla.make_tensor(dst.ptr + 8 * 32, layout)
    src1 = tla.make_tensor(source.ptr + 8 * 32, layout)
    out1 = tla.make_tensor(observed.ptr + 8 * 32, layout)
    qp0 = tla_dist.params.CopyParams(
        mode=case.mode, transport=case.engine, wqe_pipe="s" if case.engine == "udma" else None, qp_idx=0
    )
    qp1 = tla_dist.params.CopyParams(
        mode=case.mode, transport=case.engine, wqe_pipe="s" if case.engine == "udma" else None, qp_idx=1
    )
    if tla.const_expr(case.mixed):
        common.cube_work(lhs, rhs, cube_result)
    if tla.const_expr(case.action == "interlock"):
        with tla.vector():
            if tla.const_expr(case.mixed):
                flat = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
            else:
                flat = tla.arch.block_idx()
            if flat == 1:
                submit(target1, src1, qp1, peer, scratch, case.engine)
                tla_dist.quiet(qp1, peer=peer)
        # The wider UDMA completion group must finish before default CQ use.
        scope_point(case.transport, "sync")
    with tla.vector():
        if tla.const_expr(case.mixed):
            flat = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        else:
            flat = tla.arch.block_idx()
        if flat == 0:
            submit(target, src, qp0, peer, scratch, case.engine)
        if tla.const_expr(case.action in ("barrier", "interlock")):
            work_in = tla.tile_view(work_source, tla.make_shape(1, 16), tla.make_coord(flat, 0))
            work_target = tla.tile_view(work_dst, tla.make_shape(1, 16), tla.make_coord(flat, 0))
            tla.copy(work, work_in)
            tla.set_flag(work_loaded)
            tla.wait_flag(work_loaded)
            # No per-core MTE3 completion before the collective under test.
            tla.copy(work_target, work)
    if tla.const_expr(case.action in ("barrier", "interlock")):
        scope_point(case.transport, "barrier")
    else:
        scope_point(case.transport, "sync")
    with tla.vector():
        if tla.const_expr(case.mixed):
            flat = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        else:
            flat = tla.arch.block_idx()
        if tla.const_expr(case.action in ("barrier", "interlock")):
            local = tla.tile_view(work_dst, tla.make_shape(1, 16), tla.make_coord(flat, 0))
            snap = tla.tile_view(work_seen, tla.make_shape(1, 16), tla.make_coord(flat, 0))
            # Capture after barrier inside the kernel, before a Host completion
            # could hide failure to complete another AIV's local pipeline.
            observe_tile(snap, local, work, work_loaded, work_completed)
        if flat == 0:
            # Reuse the local source immediately after the completion point.
            # A prematurely returned GET/PUT can now observe corrupted payload.
            for row in tla.range(5):
                for column in tla.range(13):
                    common.backend_write(common._address(src.ptr + row * 32 + column), tla.Int64(0xC5000000), 8, 0)
                    if tla.const_expr(case.action == "interlock"):
                        common.backend_write(common._address(src1.ptr + row * 32 + column), tla.Int64(0xC5000000), 8, 0)
            if tla.const_expr(case.action in ("barrier", "interlock")):
                observe_tile(out, target, scratch, loaded, completed)
            if tla.const_expr(case.action == "interlock"):
                observe_tile(out1, target1, scratch, loaded, completed)


def run_case(runtime, action, *, transport=SyncTransport.AUTO, engine="udma"):
    if action == "publication":
        return common._publication(runtime, transport="udma")
    torch = runtime.torch
    symmetric = []

    def allocate(shape, dtype):
        tensor = runtime.shmem.symmetric_tensor(shape, dtype)
        symmetric.append(tensor)
        return tensor

    destination = allocate((14, 32), torch.float32)
    source = allocate((14, 32), torch.float32)
    control = allocate((1, 16), torch.float32)
    control_source = allocate((1, 16), torch.float32)
    sentinel = -1024.0
    launches = 0
    try:
        for mixed in (False,) if transport is SyncTransport.AUTO else (False, True):
            for mode in ("get", "put"):
                case = NetworkCase(action, mixed, mode, transport, engine)
                cpu_source = torch.full((14, 32), sentinel, dtype=torch.float32)
                expected = torch.full_like(cpu_source, sentinel)
                for slot in (0, 1):
                    row = slot * 7 + 1
                    values = torch.arange(65, dtype=torch.float32).reshape(5, 13) + runtime.rank * 1048576 + slot * 256
                    peer_values = (
                        torch.arange(65, dtype=torch.float32).reshape(5, 13) + (1 - runtime.rank) * 1048576 + slot * 256
                    )
                    cpu_source[row : row + 5, 8:21] = values
                    if slot == 0 or action == "interlock":
                        expected[row : row + 5, 8:21] = peer_values
                source.copy_(cpu_source)
                destination.fill_(sentinel)
                control.fill_(sentinel)
                control[:, 0] = 0
                control_source.fill_(sentinel)
                control_source[:, 0] = 1
                observed = torch.full_like(destination, sentinel)
                work_source = (torch.arange(1, 9, dtype=torch.float32)[:, None].expand(8, 16).contiguous()).to(
                    destination.device
                )
                work_dst = torch.full_like(work_source, sentinel)
                work_seen = torch.full_like(work_source, sentinel)
                lhs, rhs, cube_result = common._cube_inputs(runtime, 2)
                args = (
                    common._padded_view(destination),
                    common._padded_view(source),
                    common._padded_view(observed),
                    *(
                        common._view(t)
                        for t in (work_source, work_dst, work_seen, control, control_source, lhs, rhs, cube_result)
                    ),
                ) + (tla.Int32(1 - runtime.rank), case)
                artifact = common._compile(runtime, network, args, mixed=mixed)
                common._launch(runtime, artifact, args[:-1], 2)
                launches += 1
                runtime.assert_equal(destination, expected)
                runtime.assert_equal(observed, expected)
                expected_reused = cpu_source.clone()
                expected_reused[1:6, 8:21] = -2048.0
                if action == "interlock":
                    expected_reused[8:13, 8:21] = -2048.0
                runtime.assert_equal(source, expected_reused)
                expected_control = torch.full((1, 16), sentinel, dtype=torch.float32)
                expected_control[0, 0] = 0
                runtime.assert_equal(control, expected_control)
                expected_work = torch.full((8, 16), sentinel, dtype=torch.float32)
                if action in ("barrier", "interlock"):
                    participants = 4 if mixed else 2
                    expected_work[:participants] = torch.arange(1, participants + 1, dtype=torch.float32)[
                        :, None
                    ].expand(participants, 16)
                runtime.assert_equal(work_dst, expected_work)
                runtime.assert_equal(work_seen, expected_work)
                if mixed:
                    common._check_cube(runtime, cube_result)
    finally:
        for tensor in reversed(symmetric):
            runtime.shmem.free(tensor)
    return launches


@dataclass(frozen=True)
class ProtocolCase:
    mixed: bool = False
    icache: bool = False
    mixed_transports: bool = False
    revision: int = 0
    ratio: int = 2


@tla.kernel
def protocol(
    flags: tla.Tensor,
    observed: tla.Tensor,
    done: tla.Tensor,
    lhs: tla.Tensor,
    rhs: tla.Tensor,
    cube_result: tla.Tensor,
    rank: tla.Int32,
    world: tla.Int32,
    writers: tla.Int32,
    iterations: tla.Int32,
    first: tla.Int32,
    wide: tla.Int64,
    last: tla.Int32,
    case: tla.Constexpr[ProtocolCase],
):
    if tla.const_expr(case.mixed):
        common.cube_work(lhs, rhs, cube_result)
        with tla.cube():
            if tla.arch.block_idx() == 0:
                common.backend_await_started(common._address(done.ptr))
    with tla.vector():
        if tla.const_expr(case.icache):
            tla.arch.icache_prefetch(2)
        if tla.const_expr(case.mixed):
            flat = tla.arch.block_idx() * case.ratio + tla.arch.sub_block_idx()
        else:
            flat = tla.arch.block_idx()
        # A real IR change makes the second binary independent of the first.
        common.backend_delay(case.revision)
        for iteration in tla.range(iterations):
            if rank == world - 1 and flat == writers - 1:
                common.backend_delay(100000)
            value = (rank + 1) * 1000000 + (iteration + 1) * 100 + flat
            common.backend_write(common._address(flags.ptr + flat * 16), tla.Int64(value), 2, 0)
            tla_dist.sync_all(SyncTransport.UDMA)
            for peer in tla.range(world):
                remote = tla_dist.shmem_ptr(flags.ptr + flat * 16, peer)
                offset = ((iteration * world + peer) * writers + flat) * 64
                common.backend_observe(common._address(remote), common._address(observed.ptr + offset), 2)
            # Do not let a fast next iteration overwrite the snapshot oracle.
            tla_dist.barrier_all(SyncTransport.UDMA)
            if tla.const_expr(case.mixed_transports):
                tla_dist.sync_all(SyncTransport.MTE)
                tla_dist.sync_all(SyncTransport.AUTO)
        # The actual C++ pass appends its hidden i64 after these interleaved
        # user scalars. Snapshot them independently of the state pointer.
        common.backend_write(common._address(observed.ptr + flat * 64 + 8), tla.Int64(first), 7, 0)
        common.backend_write(common._address(observed.ptr + flat * 64 + 16), wide, 7, 0)
        common.backend_write(common._address(observed.ptr + flat * 64 + 24), tla.Int64(last), 7, 0)
        if flat == 0:
            common.backend_write(common._address(done.ptr), tla.Int64(1), 2, 0)


# Reuse one implementation body; the pinned decorator controls the true ABI
# ratio without a dummy Cube function or duplicated algorithm.
protocol_1_1 = tla.kernel(core_ratio=tla.arch.C1V1)(protocol.fn)


def _arena_copy(runtime, *, write=None):
    """Controlled test oracle, called only after explicit device completion."""
    arena = runtime.shmem._sync_arena
    size = int(arena.owner.length)
    library = ctypes.CDLL("libascendcl.so")
    copy = library.aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    data = (ctypes.c_uint8 * size)()
    status = copy(ctypes.addressof(data), size, int(arena.owner.addr), size, 2)
    if status:
        raise RuntimeError(f"arena D2H failed: {status}")
    content = bytearray(data)
    padding = arena.address - int(arena.owner.addr)
    if write is not None:
        for line in range(arena.rounds + 1):
            struct.pack_into("<Q", content, padding + line * 64, write)
        source = (ctypes.c_uint8 * size).from_buffer_copy(content)
        status = copy(int(arena.owner.addr), size, ctypes.addressof(source), size, 1)
        if status:
            raise RuntimeError(f"arena H2D seed failed: {status}")
    return arena, content, padding


def run_protocol(runtime, case, *, iterations=100, seed=None, cache_paths=True):
    torch = runtime.torch
    blocks = 2
    writers = blocks * (case.ratio if case.mixed else 1)
    flag = runtime.shmem.symmetric_tensor((1, (writers + 2) * 16), torch.int32)
    # Adjacent symmetric storage detects any arena-slot/padding overrun.
    guard = runtime.shmem.symmetric_tensor((1, 64), torch.uint8)
    launches = 0
    alternate = None

    def restore_arena():
        nonlocal alternate
        if alternate is None:
            return
        original, replacement, old_bytes = alternate
        from catccos.tla_dist import _sync_state
        import shmem

        with _sync_state._LOCK:
            _sync_state._ARENAS[original.key] = original
            runtime.shmem._sync_arena = original
        _, current, _ = _arena_copy(runtime)
        runtime.check_errors(None if current == old_bytes else "cached artifact touched the inactive old arena")
        shmem.core.free(replacement.owner)
        alternate = None

    try:
        guard.fill_(0x6D)
        root = torch.full(
            (1, iterations * runtime.world_size * writers * 64 + 128), 0x5A, dtype=torch.uint8, device=flag.device
        )
        observation = common._view(root[:, 64:-64]).mark_layout_dynamic()
        done = torch.zeros((1, 16), dtype=torch.int32, device=flag.device)
        lhs, rhs, cube_result = common._cube_inputs(runtime, blocks)
        args = tuple(common._view(value) for value in (flag[:, 16:], done, lhs, rhs, cube_result))
        user = (
            args[0],
            observation,
            *args[1:],
            tla.Int32(runtime.rank),
            tla.Int32(runtime.world_size),
            tla.Int32(writers),
            tla.Int32(iterations),
            tla.Int32(17),
            tla.Int64(0x123456789ABC),
            tla.Int32(29),
        )
        torch.npu.synchronize()
        runtime.dist.barrier()
        seeded = None
        if seed is not None:
            seeded = _arena_copy(runtime, write=seed)
            runtime.dist.barrier()
        arena, initial, padding = _arena_copy(runtime)
        if seeded is not None:
            seeded_arena, seeded_content, seeded_padding = seeded
            runtime.check_errors(
                None
                if arena is seeded_arena and initial == seeded_content and padding == seeded_padding
                else "arena seed readback mismatch"
            )
        common._evidence(
            runtime,
            "arena-initial",
            {
                "generation": arena.generation,
                "address": arena.address,
                "raw_address": int(arena.owner.addr),
                "padding": padding,
                "bytes": arena.usable_bytes,
                "rounds": arena.rounds,
                "seed": seed,
            },
        )
        first = None
        phases = ("first", "memory", "disk", "other-binary", "first-again", "new-arena") if cache_paths else ("first",)
        for phase in phases:
            if phase == "disk":
                from catccos.tla_dist.compiler import _execution

                _execution._MEMORY_COMPILE_CACHE.clear()
            if phase in ("first-again", "new-arena"):
                artifact = first
            else:
                selected = replace(case, revision=case.revision + 1000) if phase == "other-binary" else case
                kernel = protocol_1_1 if selected.mixed and selected.ratio == 1 else protocol
                artifact = common._compile(runtime, kernel, (*user, selected), mixed=selected.mixed)
                if phase == "first":
                    expected_phase = os.environ.get("VQR_SYNC_CACHE_EXPECT")
                    runtime.check_errors(
                        None
                        if runtime._last_compile_phase in ("fresh", "disk")
                        and (expected_phase is None or runtime._last_compile_phase == expected_phase)
                        else "UDMA first cache path did not match its declared phase"
                    )
                if phase == "memory":
                    runtime.check_errors(
                        None if runtime._last_compile_phase == "memory" else "UDMA binder memory path was not a hit"
                    )
                if phase == "disk":
                    runtime.check_errors(
                        None if runtime._last_compile_phase == "disk" else "UDMA binder disk path recompiled"
                    )
            if first is None:
                first = artifact
            if phase == "new-arena":
                # Controlled internal-ABI experiment: keep A allocated while B
                # becomes this runtime's descriptor, proving the same compiled
                # artifact looks up B on every launch. No vendor state changes.
                import shmem
                from catccos.tla_dist import _sync_state

                original = runtime.shmem._sync_arena
                owner = shmem.core.calloc(1, original.usable_bytes + 63, shmem.core.MemType.DEVICE_SIDE)
                replacement = replace(
                    original,
                    owner=owner,
                    address=(int(owner.addr) + 63) & ~63,
                    generation=next(_sync_state._GENERATIONS),
                )
                assert replacement.address != original.address
                alternate = original, replacement, initial
                with _sync_state._LOCK:
                    _sync_state._ARENAS[original.key] = replacement
                    runtime.shmem._sync_arena = replacement
                arena, initial, padding = _arena_copy(runtime)
            flag.fill_(-17)
            root.fill_(0x5A)
            done.zero_()
            cube_result.fill_(-1)
            before = struct.unpack_from("<Q", initial, padding)[0]
            common._launch(runtime, artifact, user, blocks)
            launches += 1
            arena, after, padding = _arena_copy(runtime)
            expected_epoch = before + 2 * iterations
            if expected_epoch > 2**64 - 1:
                raise AssertionError("positive epoch test would wrap")
            expected_arena = bytearray(initial)
            for line in range(arena.rounds + 1):
                struct.pack_into("<Q", expected_arena, padding + line * 64, expected_epoch)
            runtime.check_errors(None if after == expected_arena else "UDMA epoch/round slot/padding mismatch")
            expected = bytearray([0x5A] * root.numel())
            for iteration in range(iterations):
                for peer in range(runtime.world_size):
                    for flat in range(writers):
                        offset = 64 + ((iteration * runtime.world_size + peer) * writers + flat) * 64
                        value = (peer + 1) * 1000000 + (iteration + 1) * 100 + flat
                        struct.pack_into("<Q", expected, offset, value)
            for flat in range(writers):
                for offset, value in ((8, 17), (16, 0x123456789ABC), (24, 29)):
                    struct.pack_into("<Q", expected, 64 + flat * 64 + offset, value)
            runtime.check_errors(
                None
                if bytes(root.cpu().reshape(-1).tolist()) == expected
                else "UDMA returned before WORLD/AIV publication or corrupted observation guards"
            )
            expected_flags = torch.full((1, (writers + 2) * 16), -17, dtype=torch.int32)
            for flat in range(writers):
                expected_flags[0, (flat + 1) * 16] = (runtime.rank + 1) * 1000000 + iterations * 100 + flat
            runtime.assert_equal(flag, expected_flags)
            runtime.assert_equal(guard, torch.full((1, 64), 0x6D, dtype=torch.uint8))
            runtime.check_errors(
                None if done.cpu()[0, 0].item() == 1 else "UDMA AIV path did not release the independent AIC witness"
            )
            if case.mixed:
                common._check_cube(runtime, cube_result)
            common._evidence(
                runtime,
                "arena-observed",
                {
                    "phase": phase,
                    "generation": arena.generation,
                    "address": arena.address,
                    "epoch": expected_epoch,
                    "iterations": iterations,
                    "collective_calls": 2 * iterations,
                    "mixed_transports": case.mixed_transports,
                },
            )
            initial = after
            if phase == "new-arena":
                restore_arena()
    finally:
        restore_arena()
        for tensor in (guard, flag):
            runtime.shmem.free(tensor)
    return launches


def manifest(world_size=2):
    if world_size == 2:
        for transport in (SyncTransport.AUTO, SyncTransport.UDMA):
            for action in ("barrier", "interlock"):
                yield f"udma/{transport.value}/{action}", ("network", transport, action)
        yield "udma/publication-two-slot", ("network", SyncTransport.UDMA, "publication")
    yield f"udma/resource/world{world_size}/ub-guards", ("resource",)
    for mixed, ratio in ((False, 1), (True, 1), (True, 2)):
        for icache in (False, True):
            revision = 10 + int(mixed) * 4 + ratio * 2 + int(icache)
            carrier = f"mix-c1v{ratio}" if mixed else "aiv"
            yield (
                f"udma/protocol/world{world_size}/{carrier}/cache-{'icache' if icache else 'normal'}",
                ("protocol", ProtocolCase(mixed=mixed, icache=icache, revision=revision, ratio=ratio), 100, None, True),
            )
    yield (
        f"udma/protocol/world{world_size}/mixed-transports",
        ("protocol", ProtocolCase(mixed_transports=True, revision=30), 4, None, False),
    )
    yield f"udma/protocol/world{world_size}/unsigned-high", ("protocol", ProtocolCase(revision=31), 1, 2**63 - 1, False)
    # Last: reaching MAX is legal; no later UDMA collective may advance it.
    yield f"udma/protocol/world{world_size}/epoch-max", ("protocol", ProtocolCase(revision=32), 1, 2**64 - 3, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", default="*")
    parser.add_argument("--iterations", type=int, help="development probe override; frozen acceptance uses defaults")
    parser.add_argument("--world-size", type=int, choices=(1, 2, 3), default=int(os.environ.get("WORLD_SIZE", "2")))
    args = parser.parse_args()
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    cases = [(name, item) for name, item in manifest(args.world_size) if fnmatch.fnmatch(name, args.case)]
    if not cases:
        parser.error("no matching cases")
    if args.list:
        for name, _ in cases:
            print(name)
        return 0
    if int(os.environ.get("WORLD_SIZE", "0")) != args.world_size:
        parser.error("torchrun WORLD_SIZE must match --world-size")
    from test_remote_copy_udma import initialized_runtime

    with initialized_runtime() as runtime:
        for name, item in cases:
            if runtime.rank == 0:
                common._record(f"RUN {name}")
            if item[0] == "resource":
                launches = common._resource(runtime, "udma")
            elif item[0] == "network":
                launches = run_case(runtime, item[2], transport=item[1])
            else:
                launches = run_protocol(
                    runtime,
                    item[1],
                    iterations=args.iterations if args.iterations is not None and item[3] is None else item[2],
                    seed=item[3],
                    cache_paths=item[4],
                )
            common._evidence(
                runtime, "cases", {"id": name, "rank": runtime.rank, "launches": launches, "device_pass": True}
            )
            common._record(f"DEVICE_PASS {name} rank={runtime.rank} launches={launches}")
            runtime.dist.barrier()
            if runtime.rank == 0:
                common._record(f"PASS {name}")
        if runtime.rank == 0:
            common._record(f"{len(cases)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
