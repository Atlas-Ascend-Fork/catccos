# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通信行分工与非阻塞 Combine 的调度契约。"""

from types import SimpleNamespace

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")

from examples.mega_moe import communication, protocol, schedule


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
    owned_rows = schedule.owned_rows.__wrapped__
    assignments = [owned_rows(worker, workers, wave, global_start, rows) for worker in range(workers)]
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


def small_ready_layout(hidden=576):
    return SimpleNamespace(
        dispatch=SimpleNamespace(hidden=hidden, ready_stride=64, ready_words=16),
        intermediate=512,
        gmm1_tile_n=256,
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
        _layout=small_ready_layout(),
    )
    assert completed == 1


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
    monkeypatch.setattr(communication.combine, "send_rows", lambda *args: sends.append(args))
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
        rows=513,
        _layout=layout,
    )
    assert result == completed
    assert reads == [ready_tensor.ptr_with_coord + 144]
    assert sends == ([(gmm2_output, metadata, expanded, ub, 1513, 128, layout.combine)] if completed else [])


def test_priority_yields_unready_combine_to_activation(monkeypatch, host_control_flow):
    inputs = {
        name: object()
        for name in (
            "packed",
            "routes",
            "prefix",
            "data",
            "scales",
            "metadata",
            "dispatch_ready",
            "gate_up",
            "gmm1_ready",
            "activation",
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
    inputs["gmm1_ready"] = SimpleNamespace(ptr_with_coord=256)
    inputs["gmm2_ready"] = SimpleNamespace(ptr_with_coord=512)
    layout = small_ready_layout(hidden=64)
    events, readiness_reads = [], []
    state = {"gmm1": 1, "gmm2": 0}
    empty_slice = (0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0)
    # 不同 wave 标记验证 Dispatch/Combine 各自使用自己的通信游标。
    plans = iter(
        [
            (2, 0, 756, -1, 1, 7, 1, 0, 500, 256, 1),
            (3, 0, 1512, -1, 1, 11, 2, 256, 1000, 256, 1),
            empty_slice,
            empty_slice,
        ]
    )
    owned_plans = iter(
        [
            (3, 0, 1512, -1, 1, 5, 0, 2, 256, 1000, 256, 1, 2, 0, 1),
            (0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        ]
    )
    monkeypatch.setattr(schedule, "plan_next_expert_slice", lambda *args: next(plans))
    monkeypatch.setattr(schedule, "next_owned_slice", lambda *args: next(owned_plans))
    monkeypatch.setattr(schedule, "block_coord", lambda tile, *args: (0, tile * 256, 256, 256))

    def load(ptr):
        if ptr == inputs["gmm1_ready"].ptr_with_coord:
            return state["gmm1"]
        assert ptr == inputs["gmm2_ready"].ptr_with_coord + 144
        assert len(readiness_reads) < 2, "unready Combine must return to the scheduler"
        readiness_reads.append(state["gmm2"])
        return state["gmm2"]

    def activate(*args):
        tile = args[10] // 256
        events.append(f"activate{tile}")
        if tile == 1:
            state["gmm2"] = 1

    def dispatch(*args):
        assert args[11] == 7
        assert args[16:20] == (-1, 0, 0, 0)
        events.append("dispatch")
        return args[12], 0, 0, 0

    def send(*args):
        assert args == (
            inputs["gmm2_output"],
            inputs["metadata"],
            inputs["expanded"],
            inputs["ub"],
            1256,
            256,
            layout.combine,
        )
        events.append("combine")

    def backoff():
        events.append("poll")
        state["gmm1"] = 2

    owned = schedule.owned_rows

    def combine_owned_rows(worker, workers, wave, global_start, rows):
        assert wave == 11
        return owned(worker, workers, wave, global_start, rows)

    monkeypatch.setattr(schedule, "owned_rows", combine_owned_rows)
    monkeypatch.setattr(communication.tla.arch, "load_bypass_dcache", load)
    monkeypatch.setattr(communication, "activate_tile", activate)
    monkeypatch.setattr(communication, "dispatch_slice", dispatch)
    monkeypatch.setattr(communication.combine, "send_rows", send)
    monkeypatch.setattr(protocol, "poll_backoff", backoff)
    monkeypatch.setattr(communication, "try_combine_slice", communication.try_combine_slice.__wrapped__)
    communication.run_priority.__wrapped__(**inputs, rank=0, worker=0, workers=1, _layout=layout)
    assert events == ["activate0", "dispatch", "poll", "activate1", "combine"]


@pytest.fixture
def dispatch_peer_statistics(monkeypatch, host_control_flow):
    # 执行真实 dispatch_slice 控制流，仅替换 UB 描述符、DMA 和底层分发。
    monkeypatch.setattr(communication.tla, "range", range)
    prefix = [9, 12, 12, 12, 25, 27]
    prefix_ub = [-1] * len(prefix)
    dispatched = []
    layout = SimpleNamespace(decode=False, dispatch=SimpleNamespace(world=3, prefix_bytes=32))
    monkeypatch.setattr(communication.tla, "recast_ptr", lambda ptr, **kwargs: ptr)
    monkeypatch.setattr(communication.tla, "make_shape", lambda *args: args)
    monkeypatch.setattr(communication.tla, "make_stride", lambda *args: args)
    monkeypatch.setattr(communication.tla, "make_layout", lambda *args: None)
    monkeypatch.setattr(communication.tla, "make_tensor", lambda *args: prefix_ub)

    def reload(source, ub, worker, expert, dispatch_layout):
        prefix_ub[:] = source

    def dispatch(*args):
        dispatched.append((*args[10:18], tuple(args[2])))

    monkeypatch.setattr(communication.dispatch, "reload_dispatch_prefix", reload)
    monkeypatch.setattr(
        communication.dispatch,
        "peer_count",
        communication.dispatch.peer_count.__wrapped__,
    )
    monkeypatch.setattr(communication.dispatch, "dispatch_expert_slice_scratch", dispatch)

    def run(expert, begin, rows, wave, cache, *, worker=0, workers=1, base=0):
        return communication.dispatch_slice.__wrapped__(
            None,
            None,
            prefix,
            None,
            None,
            None,
            None,
            128,
            0,
            worker,
            workers,
            wave,
            expert,
            begin,
            base,
            rows,
            *cache,
            layout,
        )

    return SimpleNamespace(
        run=run,
        prefix=prefix,
        prefix_ub=prefix_ub,
        dispatched=dispatched,
    )


def test_dispatch_reuses_peer_statistics_across_slices_and_ub_reuse(
    dispatch_peer_statistics,
):
    state = dispatch_peer_statistics
    cache = state.run(0, 0, 5, 0, (-1, 0, 0, 0))
    assert cache == (0, 0, 9, 12)
    # 模拟激活复用 UB 后，下一 wave 必须拿到正确的 prefix。
    state.prefix_ub[:] = [-999] * len(state.prefix_ub)
    cache = state.run(0, 5, 7, 1, cache)
    assert cache == (0, 0, 9, 12)
    assert state.dispatched == [
        (0, 0, 0, 0, 5, 12, 0, 9, tuple(state.prefix)),
        (1, 0, 0, 5, 12, 12, 0, 9, tuple(state.prefix)),
    ]


def test_dispatch_refreshes_peer_statistics_when_slice_expert_changes(
    dispatch_peer_statistics,
):
    state = dispatch_peer_statistics
    cache = state.run(0, 0, 12, 0, (-1, 0, 0, 0))
    cache = state.run(1, 0, 15, 1, cache)
    assert cache == (1, 0, 13, 15)
    assert state.dispatched[-1][5:8] == (15, 0, 13)


def test_prefill_dispatch_skips_empty_worker_and_preserves_cache(dispatch_peer_statistics):
    state = dispatch_peer_statistics
    cache = state.run(0, 0, 12, 0, (-1, 0, 0, 0), worker=3, workers=4)
    assert cache == (0, 0, 9, 12)
    state.prefix_ub[:] = [-999] * len(state.prefix_ub)

    after_empty = state.run(1, 0, 2, 0, cache, worker=3, workers=4, base=12)
    assert after_empty == cache
    assert state.prefix_ub == [-999] * len(state.prefix_ub)
    assert len(state.dispatched) == 1

    # The wave shift now gives this worker one row for expert 1.
    refreshed = state.run(1, 0, 2, 3, after_empty, worker=3, workers=4, base=12)
    assert refreshed == (1, 0, 13, 15)
    assert state.dispatched[-1][5:8] == (15, 0, 13)


def test_dispatch_fresh_scheduler_state_does_not_reuse_previous_launch_counts(
    dispatch_peer_statistics,
):
    state = dispatch_peer_statistics
    assert state.run(0, 0, 12, 0, (-1, 0, 0, 0)) == (0, 0, 9, 12)
    # 下一轮仍从 expert 0 开始，但计数已经变化。
    state.prefix[:] = [2, 6, 13, 13, 25, 27]
    assert state.run(0, 0, 13, 0, (-1, 0, 0, 0)) == (0, 2, 7, 13)
