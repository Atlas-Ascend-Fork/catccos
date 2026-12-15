# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通信行分工与非阻塞 Combine 的调度契约。"""

from types import SimpleNamespace

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")

from examples.mega_moe import activation, communication, protocol, schedule


@pytest.mark.parametrize("epoch", [0x80, 0x81, 0xFE, 0xFF])
def test_rank_handshake_preserves_unread_signal_across_phases(monkeypatch, epoch):
    # 两个 rank 各有两个 AIV，只模拟相互通信的 job。rank 0 的第一次读取
    # 推迟到 rank 1 发出第二次信号之后。若复用同一槽，第一次读取就会失败。
    words = protocol.sync_words(2)
    sync = [SimpleNamespace(ptr=r * words, ptr_with_coord=r * words) for r in range(2)]
    memory = [0] * (2 * words)
    counters = [r * words + protocol.COUNTER_WORD_OFFSET + (1 - r) * protocol.COUNTER_WORD_STRIDE for r in range(2)]
    for counter in counters:
        memory[counter] = ((epoch & 127) - 1) & 127

    class WaitingForPeer(Exception):
        pass

    def handshake(rank):
        protocol.rank_handshake.__wrapped__(sync[rank], rank, 1 - rank, 2, 2, None)

    def load(address):
        rank, offset = divmod(address, words)
        if offset >= protocol.COUNTER_WORD_OFFSET:
            return memory[address]
        if rank == 0:
            handshake(1)
            if phase % 2 == 0:
                # 在 rank 1 等待第二轮时暂停。下次重放同一计数的写入后继续。
                with pytest.raises(WaitingForPeer):
                    handshake(1)
        elif memory[address] != memory[counters[1]] + 1:
            raise WaitingForPeer
        assert memory[address] == memory[counters[rank]] + 1
        return memory[address]

    arch = SimpleNamespace(load_bypass_dcache=load, store_bypass_dcache=memory.__setitem__)
    monkeypatch.setattr(protocol, "tla", SimpleNamespace(arch=arch, range=range))
    monkeypatch.setattr(protocol.tla_dist, "shmem_ptr", lambda addr, pe: pe * words + addr % words)
    monkeypatch.setattr(protocol, "sync_aiv", lambda _: None)
    for phase in range(130):
        assert protocol.input_epoch.__wrapped__(sync[0], 1) == 0x80 | ((epoch + phase) & 127)
        handshake(0)
        assert memory[counters[0]] == memory[counters[1]]


@pytest.mark.parametrize(
    "workers,wave,global_start,rows",
    [
        (1, 0, 0, 0),
        (1, 9, 257, 513),
        (3, 0, 0, 8),
        (3, 1, 10, 8),
        (8, 13, 517, 3),
        (3, 7, 1001, 513),
    ],
)
def test_owned_rows_covers_slice_once(workers, wave, global_start, rows):
    assignments = [
        schedule.owned_rows.__wrapped__(worker, workers, wave, global_start, rows) for worker in range(workers)
    ]
    counts = [count for _begin, count in assignments]
    assert sum(counts) == rows
    assert max(counts) - min(counts) <= 1
    covered = 0
    for begin, count in sorted(item for item in assignments if item[1]):
        assert begin == covered
        covered += count
    assert covered == rows


def test_owned_rows_rotates_with_wave_and_global_start():
    owned = schedule.owned_rows.__wrapped__
    assert [owned(worker, 3, 0, 0, 8) for worker in range(3)] == [
        (0, 3),
        (3, 3),
        (6, 2),
    ]
    assert [owned(worker, 3, 1, 10, 8) for worker in range(3)] == [
        (3, 3),
        (6, 2),
        (0, 3),
    ]


@pytest.fixture
def host_control_flow(monkeypatch):
    # 执行设备函数本身的 Python body，只替换硬件标量类型与 JIT 调用入口。
    monkeypatch.setattr(communication.tla, "Int32", int)
    monkeypatch.setattr(schedule, "owned_rows", schedule.owned_rows.__wrapped__)


def test_dispatch_cursor_resumes_an_expert_in_the_next_wave(host_control_flow):
    expert_counts = {(0, 0): 0, (0, 1): 300}
    layout = SimpleNamespace(dispatch=SimpleNamespace(experts_per_rank=2, m_groups_per_wave=1))
    plan = schedule.plan_next_expert_slice.__wrapped__
    cursor = schedule.initial_expert_cursor.__wrapped__()

    cursor, expert, begin, base, rows, valid = plan(expert_counts, 0, cursor, layout)
    assert (expert, begin, base, rows, valid) == (1, 0, 0, 256, 1)
    assert cursor == schedule.ExpertSliceCursor(1, 256, 256, 300, 1, wave=0)

    cursor, expert, begin, base, rows, valid = plan(expert_counts, 0, cursor, layout)
    assert (expert, begin, base, rows, valid) == (1, 256, 0, 44, 1)
    assert cursor == schedule.ExpertSliceCursor(2, 0, 300, -1, 1, wave=1)


def test_next_owned_slice_advances_wave_past_an_unowned_slice(host_control_flow):
    expert_counts = {(1, 0): 768}
    layout = SimpleNamespace(dispatch=SimpleNamespace(experts_per_rank=1, m_groups_per_wave=1))
    # 每个 wave 只有一个 tile；worker 1 跳过第一波，领取第二波。
    cursor, start, expert, begin, base, rows, tiles, tile, valid = schedule.next_owned_slice.__wrapped__(
        expert_counts, 1, 2, schedule.initial_expert_cursor.__wrapped__(), 0, layout, 1
    )
    assert cursor == schedule.ExpertSliceCursor(0, 512, 512, 768, 1, wave=1)
    assert (start, expert, begin, base, rows, tiles, tile, valid) == (0, 0, 256, 0, 256, 1, 0, 1)


def small_ready_layout(hidden=576):
    return SimpleNamespace(
        dispatch=SimpleNamespace(hidden=hidden, ready_stride=64, ready_words=16, prefix_bytes=32),
        activation=SimpleNamespace(scratch_bytes=64),
        combine_offset=128,
        num_shared_experts=0,
        gmm2_lag=False,
        intermediate=512,
        gmm1_tile_n=256,
        gmm1=SimpleNamespace(tiles_per_m=2),
        gmm2=SimpleNamespace(tiles_per_m=(hidden + 255) // 256),
        combine=SimpleNamespace(hidden=hidden),
    )


def test_try_combine_slice_without_owned_rows_completes_without_io(monkeypatch, host_control_flow):
    def unexpected_io(*_args):
        pytest.fail("worker without owned rows must not read readiness or send")

    monkeypatch.setattr(communication.tla.arch, "load_bypass_dcache", unexpected_io)
    monkeypatch.setattr(communication.combine, "send_rows", unexpected_io)
    completed = communication.try_combine_slice.__wrapped__(
        None,
        None,
        None,
        None,
        None,
        worker=7,
        workers=8,
        wave=0,
        expert=2,
        begin=0,
        base=0,
        rows=3,
        ub_slot=1,
        events=None,
        _layout=small_ready_layout(),
    )
    assert completed == (1, 1)


@pytest.mark.parametrize("ready,completed", [(0, 0), (3, 0), (4, 1), (7, 1)])
def test_try_combine_slice_probes_once_and_sends_only_owned_rows(monkeypatch, host_control_flow, ready, completed):
    gmm2_output, metadata, expanded, ub = (object() for _ in range(4))
    ready_tensor = SimpleNamespace(ptr_with_coord=256)
    layout = small_ready_layout()
    reads, sends = [], []

    def load(ptr):
        assert not reads, "readiness must be probed once, not polled inside the helper"
        reads.append(ptr)
        return ready

    monkeypatch.setattr(communication.tla.arch, "load_bypass_dcache", load)
    monkeypatch.setattr(
        communication.combine,
        "send_rows",
        lambda *args: sends.append(args) or (args[6] + args[5]) % 2,
    )
    result = communication.try_combine_slice.__wrapped__(
        gmm2_output,
        metadata,
        expanded,
        ready_tensor,
        ub,
        worker=1,
        workers=4,
        wave=3,
        expert=2,
        begin=256,
        base=1000,
        rows=515,
        ub_slot=1,
        events=None,
        _layout=layout,
    )
    assert result == (completed, 0 if completed else 1)
    assert reads == [ready_tensor.ptr_with_coord + 144]
    assert sends == ([(gmm2_output, metadata, expanded, ub, 1514, 129, 1, None, layout.combine)] if completed else [])


def test_priority_yields_unready_combine_to_activation(monkeypatch, host_control_flow):
    inputs = {
        name: object()
        for name in (
            "packed",
            "routes",
            "expert_counts",
            "data",
            "scales",
            "metadata",
            "dispatch_ready",
            "gate_up",
            "gmm1_issued_counts",
            "gmm2_issued_counts",
            "activated",
            "activation_ready",
            "quant_data",
            "quant_scales",
            "quant_ready",
            "gmm2_output",
            "gmm2_ready",
            "expanded",
            "ub",
        )
    }
    layout = small_ready_layout(hidden=64)
    inputs["gmm1_issued_counts"] = SimpleNamespace(ptr_with_coord=256)
    inputs["gmm2_issued_counts"] = SimpleNamespace(ptr_with_coord=257)
    inputs["gmm2_ready"] = SimpleNamespace(ptr_with_coord=512)
    inputs["ub"] = 0
    events = []
    cursor = schedule.ExpertSliceCursor(1, 0, 256, -1, 1, wave=0)
    empty_slice = (cursor, 0, 0, 0, 0, 0)
    expert_slice = (cursor, 0, 0, 0, 256, 1)
    plans = iter([expert_slice, expert_slice, empty_slice, empty_slice])
    monkeypatch.setattr(schedule, "plan_next_expert_slice", lambda *args: next(plans))

    owned_slice = (cursor, 0, 0, 0, 0, 256, 1, 0, 1)
    done = (*owned_slice[:-1], 0)
    owned_plans = iter(
        [
            (layout.gmm1.tiles_per_m, owned_slice),
            (layout.gmm2.tiles_per_m, owned_slice),
            (layout.gmm1.tiles_per_m, done),
            (layout.gmm2.tiles_per_m, done),
        ]
    )

    def next_owned_slice(*args):
        tiles_per_m, plan = next(owned_plans)
        assert args[-1] == tiles_per_m
        return plan

    monkeypatch.setattr(schedule, "next_owned_slice", next_owned_slice)
    monkeypatch.setattr(schedule, "block_coord", lambda *args: (0, 0, 256, 128))

    def load(ptr):
        if ptr in (
            inputs["gmm1_issued_counts"].ptr_with_coord,
            inputs["gmm2_issued_counts"].ptr_with_coord,
        ):
            # Activation becomes issued after Dispatch publishes readiness. GMM2 is already
            # issued when Activation runs, but FIX still owes that GMM1 credit.
            return int("dispatch ready" in events)
        assert ptr == inputs["gmm2_ready"].ptr_with_coord
        events.append("probe combine")
        return int("gmm2 ready" in events)

    cube_vec1_events = SimpleNamespace(
        gmm1_ready=(object(), object()),
        gmm1_free=(object(), object()),
        gmm2_ready=object(),
        gmm2_free=object(),
    )

    def wait_flag(flag, pipe, *, aiv_id):
        assert aiv_id == 1
        if flag is cube_vec1_events.gmm1_ready[0]:
            assert pipe == communication.tla.pipes.MTE2
            events.append("gmm1 FIX")
            return
        assert flag is cube_vec1_events.gmm2_ready
        assert pipe == communication.tla.pipes.SCALAR
        assert "activation retired" in events
        events.append("gmm2 FIX")

    def set_flag(flag, pipe, *, aiv_id):
        assert aiv_id == 1
        if flag is cube_vec1_events.gmm1_free[0]:
            assert pipe == communication.tla.pipes.MTE3
            events.append("gmm1 slot released")
            return
        assert flag is cube_vec1_events.gmm2_free
        assert pipe == communication.tla.pipes.SCALAR

    def ignore(*args, **kwargs):
        pass

    monkeypatch.setattr(communication.tla.arch, "load_bypass_dcache", load)
    monkeypatch.setattr(communication.tla, "set_flag", ignore)
    monkeypatch.setattr(communication.tla, "wait_flag", ignore)
    monkeypatch.setattr(communication.tla, "cross_core_wait_flag", wait_flag)
    monkeypatch.setattr(communication.tla, "cross_core_set_flag", set_flag)
    monkeypatch.setattr(communication.gmm, "begin_completion", ignore)
    monkeypatch.setattr(protocol, "_cross_core_slot_event", protocol._cross_core_slot_event.__wrapped__)
    monkeypatch.setattr(protocol, "wait_cross_core_flag", protocol.wait_cross_core_flag.__wrapped__)
    monkeypatch.setattr(protocol, "set_cross_core_flag", protocol.set_cross_core_flag.__wrapped__)
    monkeypatch.setattr(communication.gmm, "publish_gmm2_ready", lambda *args: events.append("gmm2 ready"))
    monkeypatch.setattr(activation, "activate_tile", lambda *args: events.append("activation"))
    monkeypatch.setattr(
        activation,
        "publish_activation_ready",
        lambda *args: events.append("activation retired"),
    )

    def dispatch_slice(*args):
        events.append("dispatch ready")
        return 0, 0, 0, 0

    monkeypatch.setattr(communication, "dispatch_slice", dispatch_slice)
    monkeypatch.setattr(communication.dispatch, "begin_dispatch", ignore)
    monkeypatch.setattr(communication.dispatch, "end_dispatch", ignore)
    monkeypatch.setattr(communication.combine, "begin_combine", ignore)
    monkeypatch.setattr(communication.combine, "end_combine", ignore)
    monkeypatch.setattr(
        communication.combine,
        "send_rows",
        lambda *args: events.append("combine") or (args[6] + args[5]) % 2,
    )
    monkeypatch.setattr(protocol, "poll_backoff", ignore)
    monkeypatch.setattr(communication, "try_combine_slice", communication.try_combine_slice.__wrapped__)
    communication.run_aiv1_priority.__wrapped__(
        **inputs,
        rank=0,
        worker=0,
        workers=1,
        cube_vec1_events=cube_vec1_events,
        act_events=activation.ActivationEvents(
            gm_written=None, input_free=None, loaded=None, computed=None, reusable=None
        ),
        dispatch_events=communication.dispatch.DispatchEvents(ub_loaded=(), ub_free=(), gm_written=None),
        combine_events=communication.combine.CombineEvents(ub_loaded=(), ub_free=()),
        _layout=layout,
    )
    assert events == [
        "dispatch ready",
        "gmm1 FIX",
        "activation",
        "gmm1 slot released",
        "activation retired",
        "probe combine",
        "gmm2 FIX",
        "gmm2 ready",
        "probe combine",
        "combine",
    ]


@pytest.fixture
def dispatch_pe_statistics(monkeypatch, host_control_flow):
    # 执行真实 dispatch_slice 控制流，仅替换 UB 描述符、DMA 和底层分发。
    monkeypatch.setattr(communication.tla, "range", range)
    prefix = [9, 12, 12, 12, 25, 27]
    prefix_ub = prefix
    dispatch_ready = object()
    ub_base = 128
    dispatched = []
    layout = SimpleNamespace(
        decode=False,
        dispatch=SimpleNamespace(world=3, prefix_bytes=32, copy_offset=1056),
    )
    monkeypatch.setattr(communication.tla, "recast_ptr", lambda ptr, **kwargs: ptr)
    monkeypatch.setattr(communication.tla, "make_shape", lambda *args: args)
    monkeypatch.setattr(communication.tla, "make_stride", lambda *args: args)
    monkeypatch.setattr(communication.tla, "make_layout", lambda *args: None)
    monkeypatch.setattr(communication.tla, "make_tensor", lambda *args: prefix_ub)

    def dispatch(*args):
        assert args[6] is dispatch_ready
        assert args[7] == ub_base + layout.dispatch.copy_offset
        dispatched.append((*args[11:19], tuple(args[2])))

    monkeypatch.setattr(
        communication.dispatch,
        "pe_count",
        communication.dispatch.pe_count.__wrapped__,
    )
    monkeypatch.setattr(communication.dispatch, "dispatch_expert_slice_scratch", dispatch)

    def run(expert, begin, rows, wave, cache, *, worker=0, workers=1, base=0):
        return communication.dispatch_slice.__wrapped__(
            None,
            None,
            None,
            None,
            None,
            dispatch_ready,
            ub_base,
            0,
            worker,
            workers,
            wave,
            expert,
            begin,
            base,
            rows,
            *cache,
            None,
            layout,
        )

    return SimpleNamespace(
        run=run,
        prefix=prefix,
        prefix_ub=prefix_ub,
        dispatched=dispatched,
    )


def test_dispatch_reuses_resident_prefix_and_pe_statistics_across_slices(
    dispatch_pe_statistics,
):
    state = dispatch_pe_statistics
    cache = state.run(0, 0, 5, 0, (-1, 0, 0, 0))
    assert cache == (0, 0, 9, 12)
    cache = state.run(0, 5, 7, 1, cache)
    assert cache == (0, 0, 9, 12)
    assert state.dispatched == [
        (0, 0, 0, 0, 5, 12, 0, 9, tuple(state.prefix)),
        (1, 0, 0, 5, 12, 12, 0, 9, tuple(state.prefix)),
    ]


def test_dispatch_refreshes_pe_statistics_when_slice_expert_changes(
    dispatch_pe_statistics,
):
    state = dispatch_pe_statistics
    cache = state.run(0, 0, 12, 0, (-1, 0, 0, 0))
    cache = state.run(1, 0, 15, 1, cache)
    assert cache == (1, 0, 13, 15)
    assert state.dispatched[-1][5:8] == (15, 0, 13)


def test_prefill_dispatch_skips_empty_worker_and_preserves_cache(
    dispatch_pe_statistics,
):
    state = dispatch_pe_statistics
    cache = state.run(0, 0, 12, 0, (-1, 0, 0, 0), worker=3, workers=4)
    assert cache == (0, 0, 9, 12)

    after_empty = state.run(1, 0, 2, 0, cache, worker=3, workers=4, base=12)
    assert after_empty == cache
    assert len(state.dispatched) == 1

    # The wave shift now gives this worker one row for expert 1.
    refreshed = state.run(1, 0, 2, 3, after_empty, worker=3, workers=4, base=12)
    assert refreshed == (1, 0, 13, 15)
    assert state.dispatched[-1][5:8] == (15, 0, 13)


def test_dispatch_fresh_scheduler_state_does_not_reuse_previous_launch_counts(
    dispatch_pe_statistics,
):
    state = dispatch_pe_statistics
    assert state.run(0, 0, 12, 0, (-1, 0, 0, 0)) == (0, 0, 9, 12)
    # 下一轮仍从 expert 0 开始，但计数已经变化。
    state.prefix[:] = [2, 6, 13, 13, 25, 27]
    assert state.run(0, 0, 13, 0, (-1, 0, 0, 0)) == (0, 2, 7, 13)
