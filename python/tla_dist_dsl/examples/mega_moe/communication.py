# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""AIV1 处理 FIX 完成和 SwiGLU，并交替推进 Dispatch 与 Combine。"""

from catlass import tla

from examples.mega_moe import activation, combine, dispatch, gmm, protocol, schedule
from examples.mega_moe.constants import GMM_TILE_M, SHARED_ACTIVATION_DONE_WORD, SHARED_GMM1_DONE_WORD
from examples.mega_moe.layouts import FusedLayout


@tla.jit
def dispatch_slice(
    packed: tla.Tensor,
    routes: tla.Tensor,
    data: tla.Tensor,
    scales: tla.Tensor,
    metadata: tla.Tensor,
    dispatch_ready: tla.Tensor,
    dispatch_ub: tla.Pointer,
    rank,
    worker,
    workers,
    wave,
    expert,
    begin,
    base,
    rows,
    cached_expert,
    cached_minimum,
    cached_maximum,
    cached_total,
    events: dispatch.DispatchEvents,
    _layout: FusedLayout,
):
    owned = tla.Int32(1)
    # Only slices with fewer rows than workers can leave a worker empty.
    if rows < workers:
        _offset, owned = schedule.owned_rows(worker, workers, wave, base + begin, rows)
    minimum, maximum, total = cached_minimum, cached_maximum, cached_total
    if owned > 0:
        prefix_ub = tla.make_tensor(
            tla.recast_ptr(dispatch_ub, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(_layout.dispatch.prefix_bytes // 4), tla.make_stride(1)),
        )
        if tla.const_expr(not _layout.decode):
            if cached_expert != expert:
                minimum, maximum, total = (
                    tla.Int32(0x7FFFFFFF),
                    tla.Int32(0),
                    tla.Int32(0),
                )
                for pe in tla.range(0, _layout.dispatch.world, 1):
                    count = dispatch.pe_count(prefix_ub, expert, pe, _layout.dispatch)
                    minimum, maximum, total = (
                        min(minimum, count),
                        max(maximum, count),
                        total + count,
                    )
                cached_expert = expert
        dispatch.dispatch_expert_slice_scratch(
            packed,
            routes,
            prefix_ub,
            data,
            scales,
            metadata,
            dispatch_ready,
            tla.recast_ptr(dispatch_ub + _layout.dispatch.copy_offset, dtype=tla.UInt8),
            rank,
            worker,
            workers,
            wave,
            expert,
            base,
            begin,
            begin + rows,
            total,
            minimum,
            maximum,
            events,
            _layout.dispatch,
        )
    return cached_expert, minimum, maximum, total


@tla.jit
def try_combine_slice(
    gmm2_output: tla.Tensor,
    metadata: tla.Tensor,
    expanded: tla.Tensor,
    gmm2_ready: tla.Tensor,
    combine_ub: tla.Pointer,
    worker,
    workers,
    wave,
    expert,
    begin,
    base,
    rows,
    ub_slot,
    events: combine.CombineEvents,
    _layout: FusedLayout,
):
    """无本地任务或发送完成返回 1；尚未就绪返回 0，不阻塞优先级循环。"""
    owned_begin, owned_count = schedule.owned_rows(worker, workers, wave, base + begin, rows)
    completed = tla.Int32(0)
    if owned_count == 0:
        completed = tla.Int32(1)
    else:
        index = expert * _layout.dispatch.ready_stride + begin // GMM_TILE_M * _layout.dispatch.ready_words
        producers = min(workers, (rows + (GMM_TILE_M - 1)) // GMM_TILE_M * _layout.gmm2.tiles_per_m)
        ready = tla.arch.load_bypass_dcache(gmm2_ready.ptr_with_coord + index)
        if ready >= producers:
            ub_slot = combine.send_rows(
                gmm2_output,
                metadata,
                expanded,
                combine_ub,
                base + begin + owned_begin,
                owned_count,
                ub_slot,
                events,
                _layout.combine,
            )
            completed = tla.Int32(1)
    return completed, ub_slot


@tla.jit
def run_aiv1_priority(
    packed: tla.Tensor,
    routes: tla.Tensor,
    expert_counts: tla.Tensor,
    data: tla.Tensor,
    scales: tla.Tensor,
    metadata: tla.Tensor,
    dispatch_ready: tla.Tensor,
    gate_up: tla.Tensor,
    gmm1_issued_counts: tla.Tensor,
    activated: tla.Tensor,
    activation_ready: tla.Tensor,
    quant_data: tla.Tensor,
    quant_scales: tla.Tensor,
    quant_ready: tla.Tensor,
    gmm2_output: tla.Tensor,
    gmm2_issued_counts: tla.Tensor,
    gmm2_ready: tla.Tensor,
    expanded: tla.Tensor,
    ub: tla.Pointer,
    rank,
    worker,
    workers,
    cube_vec1_events: gmm.CubeVector1Events,
    act_events: activation.ActivationEvents,
    dispatch_events: dispatch.DispatchEvents,
    combine_events: combine.CombineEvents,
    _layout: FusedLayout,
    shared_tensors=(),
    shared_done_count: tla.Tensor | None = None,
):
    # GMM1 激活按 worker 跟踪当前 slice 的 tile 进度。
    acursor = schedule.initial_expert_cursor()
    astart = tla.Int32(0)
    aexpert, abegin, abase, arows = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    tiles, tile = tla.Int32(0), tla.Int32(0)
    has_a, next_a = tla.Int32(1), tla.Int32(1)
    act_published = tla.Int32(0)
    act_ub = ub
    # 两类激活共用事件，每个 tile 返回前都已等待本次置位的事件。
    activation.begin_activation(act_events)

    # Dispatch 在每次 kernel 调用时为各 AIV1 单独初始化专家计数缓存，不占用显式 UB 区域。
    dcursor = schedule.initial_expert_cursor()
    dexpert, dbegin, dbase, drows = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    has_d, next_d = tla.Int32(1), tla.Int32(1)
    cached_expert, cached_minimum, cached_maximum, cached_total = (
        tla.Int32(-1),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
    )
    dispatch_ub = ub + _layout.activation.scratch_bytes
    dispatch.begin_dispatch(dispatch_events, _layout.dispatch)

    # Combine 发送。
    ccursor = schedule.initial_expert_cursor()
    cexpert, cbegin, cbase, crows = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    has_c, next_c = tla.Int32(1), tla.Int32(1)
    combine_slot = tla.Int32(0)
    prefer_combine = tla.Int32(0)
    combine_ub = ub + _layout.combine_offset
    combine.begin_combine(combine_events)

    # GMM2 完成通知。
    pcursor = schedule.initial_expert_cursor()
    pstart = tla.Int32(0)
    pexpert, pbegin = tla.Int32(0), tla.Int32(0)
    has_p, next_p = tla.Int32(1), tla.Int32(1)
    gmm2_published = tla.Int32(0)
    lag_waves = 1 if _layout.gmm2_lag else 0
    gmm.begin_completion(cube_vec1_events)

    # 共享专家激活。
    shared_tile = worker
    shared_readable = tla.Int32(0)
    shared_pending = tla.Int32(0)
    if tla.const_expr(_layout.num_shared_experts > 0):
        shared_pending = tla.Int32(1)
        shared_m_tiles = (_layout.num_shared_experts * _layout.tokens + (GMM_TILE_M - 1)) // GMM_TILE_M
        shared_tiles = shared_m_tiles * _layout.gmm1.tiles_per_m

    while has_d == 1 or has_a == 1 or has_c == 1 or has_p == 1 or shared_pending == 1:
        if next_a == 1:
            (
                acursor,
                astart,
                aexpert,
                abegin,
                abase,
                arows,
                tiles,
                tile,
                has_a,
            ) = schedule.next_owned_slice(
                expert_counts,
                worker,
                workers,
                acursor,
                astart,
                _layout,
                _layout.gmm1.tiles_per_m,
            )
            next_a = tla.Int32(0)
        if next_d == 1:
            dcursor, dexpert, dbegin, dbase, drows, has_d = schedule.plan_next_expert_slice(
                expert_counts, worker, dcursor, _layout
            )
            next_d = tla.Int32(0)
        if next_c == 1:
            ccursor, cexpert, cbegin, cbase, crows, has_c = schedule.plan_next_expert_slice(
                expert_counts, worker, ccursor, _layout
            )
            next_c = tla.Int32(0)
        if next_p == 1:
            (
                pcursor,
                pstart,
                pexpert,
                pbegin,
                pbase,
                prows,
                _ptiles,
                _ptile,
                has_p,
            ) = schedule.next_owned_slice(
                expert_counts,
                worker,
                workers,
                pcursor,
                pstart,
                _layout,
                _layout.gmm2.tiles_per_m,
            )
            next_p = tla.Int32(0)
        progressed = tla.Int32(0)
        # Waiting on a GMM2 FIX event can block Scalar. All earlier GMM1
        # events must already have been consumed to keep FIX credits flowing.
        activation_ahead = acursor.wave > pcursor.wave + lag_waves
        if has_p == 1 and (has_a == 0 or activation_ahead):
            gmm2_issued = tla.arch.load_bypass_dcache(
                gmm2_issued_counts.ptr_with_coord + worker * _layout.dispatch.ready_words
            )
            if gmm2_issued > gmm2_published:
                tla.cross_core_wait_flag(cube_vec1_events.gmm2_ready, tla.pipes.SCALAR, aiv_id=1)
                gmm.publish_gmm2_ready(gmm2_ready, pexpert, pbegin, _layout.dispatch)
                tla.cross_core_set_flag(cube_vec1_events.gmm2_free, tla.pipes.SCALAR, aiv_id=1)
                gmm2_published += 1
                next_p = tla.Int32(1)
                progressed = tla.Int32(1)
        if has_a == 1:
            gmm1_issued = tla.arch.load_bypass_dcache(
                gmm1_issued_counts.ptr_with_coord + worker * _layout.dispatch.ready_words
            )
            if gmm1_issued > act_published:
                m, n, rows, columns = schedule.block_coord(tile, arows, _layout.intermediate, _layout.gmm1_tile_n)
                protocol.wait_cross_core_flag(act_published % 2, cube_vec1_events.gmm1_ready, tla.pipes.MTE2, aiv_id=1)
                tla.wait_flag(act_events.input_free)
                activation.activate_tile(
                    gate_up,
                    activated,
                    quant_data,
                    quant_scales,
                    act_ub,
                    abase + abegin + m,
                    n,
                    rows,
                    columns,
                    act_events,
                    _layout,
                )
                tla.set_flag(act_events.input_free)
                protocol.set_cross_core_flag(act_published % 2, cube_vec1_events.gmm1_free, tla.pipes.MTE3, aiv_id=1)
                tla.set_flag(act_events.gm_written)
                tla.wait_flag(act_events.gm_written)
                ready_index = (
                    aexpert * _layout.dispatch.ready_stride + (abegin + m) // GMM_TILE_M * _layout.dispatch.ready_words
                )
                activation.publish_activation_ready(
                    quant_ready,
                    activation_ready,
                    ready_index,
                    _layout,
                )
                act_published += 1
                progressed = tla.Int32(1)
                tile += workers
                if tile >= tiles:
                    next_a = tla.Int32(1)
        if tla.const_expr(_layout.num_shared_experts > 0):
            if shared_pending == 1:
                if shared_readable == 0:
                    gmm1_done_count = tla.arch.load_bypass_dcache(
                        shared_done_count.ptr_with_coord + SHARED_GMM1_DONE_WORD
                    )
                    if gmm1_done_count == workers:
                        shared_readable = tla.Int32(1)
                if shared_readable == 1:
                    if shared_tile < shared_tiles:
                        shared_row, shared_column, shared_rows, shared_columns = schedule.block_coord(
                            shared_tile,
                            tla.Int32(_layout.num_shared_experts * _layout.tokens),
                            _layout.intermediate,
                            _layout.gmm1_tile_n,
                        )
                        tla.wait_flag(act_events.input_free)
                        activation.activate_tile(
                            shared_tensors.gate_up,
                            None,
                            shared_tensors.quant_data,
                            shared_tensors.quant_scales,
                            act_ub,
                            shared_row,
                            shared_column,
                            shared_rows,
                            shared_columns,
                            act_events,
                            _layout,
                            shared=True,
                        )
                        tla.set_flag(act_events.input_free)
                        shared_tile += workers
                    if shared_tile >= shared_tiles:
                        tla.set_flag(act_events.gm_written)
                        tla.wait_flag(act_events.gm_written)
                        tla.arch.atomic_add(shared_done_count.ptr + SHARED_ACTIVATION_DONE_WORD, 1)
                        shared_pending = tla.Int32(0)
                    progressed = tla.Int32(1)
        combined = tla.Int32(0)
        if has_c == 1 and (prefer_combine == 1 or has_d == 0):
            combined, combine_slot = try_combine_slice(
                gmm2_output,
                metadata,
                expanded,
                gmm2_ready,
                combine_ub,
                worker,
                workers,
                ccursor.wave,
                cexpert,
                cbegin,
                cbase,
                crows,
                combine_slot,
                combine_events,
                _layout,
            )
        if combined == 1:
            next_c = tla.Int32(1)
            prefer_combine = tla.Int32(0)
            progressed = tla.Int32(1)
        elif has_d == 1:
            (
                cached_expert,
                cached_minimum,
                cached_maximum,
                cached_total,
            ) = dispatch_slice(
                packed,
                routes,
                data,
                scales,
                metadata,
                dispatch_ready,
                dispatch_ub,
                rank,
                worker,
                workers,
                dcursor.wave,
                dexpert,
                dbegin,
                dbase,
                drows,
                cached_expert,
                cached_minimum,
                cached_maximum,
                cached_total,
                dispatch_events,
                _layout,
            )
            next_d = tla.Int32(1)
            prefer_combine = tla.Int32(1)
            progressed = tla.Int32(1)
        if progressed == 0 and (has_a == 1 or has_c == 1 or has_p == 1):
            protocol.poll_backoff()
    activation.end_activation(act_events)
    dispatch.end_dispatch(dispatch_events, _layout.dispatch)
    combine.end_combine(combine_events)
