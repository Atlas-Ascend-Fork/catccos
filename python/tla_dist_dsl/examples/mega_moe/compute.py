# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""AIC 与 AIV0 重放相同的 wave 顺序，共用一套 L1/L0 和权重事件。"""

from catlass import tla

from examples.mega_moe import gmm, protocol, schedule, weight_prologue
from examples.mega_moe.constants import GMM_TILE_M, GMM2_ISSUED_WORD
from examples.mega_moe.layouts import FusedLayout


@tla.jit
def compute_gmm_slice(
    data: tla.Tensor,
    scales: tla.Tensor,
    weight_scales: tla.Tensor,
    output: tla.Tensor,
    input_ready: tla.Tensor,
    output_ready: tla.Tensor,
    l1: tla.Pointer,
    l0a: tla.Pointer,
    l0b: tla.Pointer,
    l0c: tla.Pointer,
    expert,
    begin,
    base,
    rows,
    first_tile,
    tiles,
    worker,
    workers,
    issued_count,
    slots: tuple[tla.Int32, tla.Int32, tla.Int32, tla.Int32, tla.Int32],
    cube_events: gmm.CubeEvents,
    cube_vec0_events: weight_prologue.CubeVector0Events,
    cube_vec1_events: gmm.CubeVector1Events,
    _layout: FusedLayout,
    second: tla.Constexpr[bool],
):
    last_m = tla.Int32(-1)
    for tile in tla.range(first_tile, tiles, workers):
        if tla.const_expr(second):
            m, n, am, an = schedule.block_coord(
                tile,
                rows,
                _layout.dispatch.hidden,
                _layout.gmm2.tile_n,
            )
            target = tla.Int32(_layout.gmm1.tiles_per_m)
        else:
            m, n, am, an = schedule.block_coord(
                tile,
                rows,
                _layout.intermediate,
                _layout.gmm1_tile_n,
            )
            target = am
        if m != last_m:
            index = expert * _layout.dispatch.ready_stride + (begin + m) // GMM_TILE_M * _layout.dispatch.ready_words
            ready_ptr = input_ready.ptr_with_coord + index
            ready = tla.arch.load_bypass_dcache(ready_ptr)
            while ready != target:
                protocol.poll_backoff()
                ready = tla.arch.load_bypass_dcache(ready_ptr)
            last_m = m
        if tla.const_expr(second):
            config = _layout.gmm2
        else:
            config = _layout.gmm1
            n *= 2
            an *= 2
            protocol.wait_cross_core_flag(issued_count % 2, cube_vec1_events.gmm1_free, tla.pipes.FIX, aiv_id=1)
        row = base + begin + m
        slots = gmm.compute_projection(
            data,
            None,
            scales,
            weight_scales,
            output,
            l1,
            l0a,
            l0b,
            l0c,
            expert,
            row,
            row,
            n,
            am,
            an,
            slots,
            cube_vec0_events,
            cube_events,
            config,
        )
        if tla.const_expr(not second):
            protocol.set_cross_core_flag(issued_count % 2, cube_vec1_events.gmm1_ready, tla.pipes.FIX, aiv_id=1)
            issued_count += 1
            tla.arch.store_bypass_dcache(
                output_ready.ptr_with_coord + worker * _layout.dispatch.ready_words,
                issued_count,
            )
    if tla.const_expr(second):
        # Scalar publishes issuance. AIV1 publishes slice-ready after FIX.
        tla.cross_core_wait_flag(cube_vec1_events.gmm2_free, tla.pipes.FIX, aiv_id=1)
        tla.cross_core_set_flag(cube_vec1_events.gmm2_ready, tla.pipes.FIX, aiv_id=1)
        issued_count += 1
        tla.arch.store_bypass_dcache(
            output_ready.ptr_with_coord + (worker * _layout.dispatch.ready_words + GMM2_ISSUED_WORD),
            issued_count,
        )
    return issued_count, slots


@tla.jit
def produce_weight_slice(
    weights: tla.Tensor,
    ub: tla.Pointer,
    l1: tla.Pointer,
    expert,
    rows,
    first_tile,
    tiles,
    workers,
    slots: tuple[tla.Int32, tla.Int32, tla.Int32],
    vec0_events: weight_prologue.Vector0Events,
    cube_vec0_events: weight_prologue.CubeVector0Events,
    _layout: FusedLayout,
    second: tla.Constexpr[bool],
):
    for tile in tla.range(first_tile, tiles, workers):
        if tla.const_expr(second):
            _m, n, am, an = schedule.block_coord(
                tile,
                rows,
                _layout.dispatch.hidden,
                _layout.gmm2.tile_n,
            )
            config = _layout.gmm2
        else:
            _m, n, am, an = schedule.block_coord(
                tile,
                rows,
                _layout.intermediate,
                _layout.gmm1_tile_n,
            )
            config = _layout.gmm1
            n *= 2
            an *= 2
        slots = weight_prologue.produce_weight_projection(
            weights,
            ub,
            l1,
            expert,
            n,
            am,
            an,
            rows <= GMM_TILE_M,
            slots,
            vec0_events,
            cube_vec0_events,
            config,
        )
    return slots


@tla.jit
def run_waves(
    data: tla.Tensor,
    scales: tla.Tensor,
    weight1: tla.Tensor,
    scale1: tla.Tensor,
    gate_up: tla.Tensor,
    dispatch_ready: tla.Tensor,
    gmm1_ready: tla.Tensor,
    quant_data: tla.Tensor,
    quant_scales: tla.Tensor,
    weight2: tla.Tensor,
    scale2: tla.Tensor,
    gmm2_output: tla.Tensor,
    quant_ready: tla.Tensor,
    expert_counts: tla.Tensor,
    ub: tla.Pointer,
    l1: tla.Pointer,
    l0a: tla.Pointer,
    l0b: tla.Pointer,
    l0c: tla.Pointer,
    worker,
    workers,
    cube_events: gmm.CubeEvents,
    vec0_events: weight_prologue.Vector0Events | None,
    cube_vec0_events: weight_prologue.CubeVector0Events,
    cube_vec1_events: gmm.CubeVector1Events,
    _layout: FusedLayout,
    producer: tla.Constexpr[bool],
):
    # GMM1 和 GMM2 各自维护专家游标、tile 轮转起点和提交计数。
    gmm1_cursor = schedule.initial_expert_cursor()
    gmm1_start_block = tla.Int32(0)
    gmm1_issued_count = tla.Int32(0)
    gmm2_cursor = schedule.initial_expert_cursor()
    gmm2_start_block = tla.Int32(0)
    gmm2_issued_count = tla.Int32(0)
    experts_per_rank = _layout.dispatch.experts_per_rank
    wave_budget = _layout.dispatch.m_groups_per_wave
    lag_waves = 1 if _layout.gmm2_lag else 0
    weight_slots = (tla.Int32(0), tla.Int32(0), tla.Int32(0))
    cube_slots = (tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0))
    if tla.const_expr(producer):
        weight_prologue.begin_prologue(vec0_events)
    else:
        gmm.begin_cube(cube_events, cube_vec0_events)

    # 两段 GMM 使用各自的局部变量，避免 DSL 将它们识别为跨循环的值。
    while (gmm1_cursor.expert < experts_per_rank) | (gmm2_cursor.expert < experts_per_rank):
        used_m_blocks = tla.Int32(0)
        while gmm1_cursor.expert < experts_per_rank and used_m_blocks < wave_budget:
            (
                gmm1_cursor,
                gmm1_start_block,
                gmm1_expert,
                gmm1_begin,
                gmm1_base,
                gmm1_rows,
                gmm1_tiles,
                gmm1_first_tile,
                gmm1_has_slice,
            ) = schedule.next_owned_slice(
                expert_counts,
                worker,
                workers,
                gmm1_cursor,
                gmm1_start_block,
                _layout,
                _layout.gmm1.tiles_per_m,
                stop_at_wave_end=True,
            )
            used_m_blocks = gmm1_cursor.used_m_blocks
            if gmm1_has_slice == 1:
                if tla.const_expr(producer):
                    weight_slots = produce_weight_slice(
                        weight1,
                        ub,
                        l1,
                        gmm1_expert,
                        gmm1_rows,
                        gmm1_first_tile,
                        gmm1_tiles,
                        workers,
                        weight_slots,
                        vec0_events,
                        cube_vec0_events,
                        _layout,
                        second=False,
                    )
                else:
                    gmm1_issued_count, cube_slots = compute_gmm_slice(
                        data,
                        scales,
                        scale1,
                        gate_up,
                        dispatch_ready,
                        gmm1_ready,
                        l1,
                        l0a,
                        l0b,
                        l0c,
                        gmm1_expert,
                        gmm1_begin,
                        gmm1_base,
                        gmm1_rows,
                        gmm1_first_tile,
                        gmm1_tiles,
                        worker,
                        workers,
                        gmm1_issued_count,
                        cube_slots,
                        cube_events,
                        cube_vec0_events,
                        cube_vec1_events,
                        _layout,
                        second=False,
                    )

        # 首个 GMM2 wave 等待 GMM1 达到所需的领先量，GMM1 结束后继续收尾。
        if (gmm1_cursor.wave >= lag_waves) | (gmm1_cursor.expert >= experts_per_rank):
            used_m_blocks = tla.Int32(0)
            while gmm2_cursor.expert < experts_per_rank and used_m_blocks < wave_budget:
                (
                    gmm2_cursor,
                    gmm2_start_block,
                    gmm2_expert,
                    gmm2_begin,
                    gmm2_base,
                    gmm2_rows,
                    gmm2_tiles,
                    gmm2_first_tile,
                    gmm2_has_slice,
                ) = schedule.next_owned_slice(
                    expert_counts,
                    worker,
                    workers,
                    gmm2_cursor,
                    gmm2_start_block,
                    _layout,
                    _layout.gmm2.tiles_per_m,
                    stop_at_wave_end=True,
                )
                used_m_blocks = gmm2_cursor.used_m_blocks
                if gmm2_has_slice == 1:
                    if tla.const_expr(producer):
                        weight_slots = produce_weight_slice(
                            weight2,
                            ub,
                            l1,
                            gmm2_expert,
                            gmm2_rows,
                            gmm2_first_tile,
                            gmm2_tiles,
                            workers,
                            weight_slots,
                            vec0_events,
                            cube_vec0_events,
                            _layout,
                            second=True,
                        )
                    else:
                        gmm2_issued_count, cube_slots = compute_gmm_slice(
                            quant_data,
                            quant_scales,
                            scale2,
                            gmm2_output,
                            quant_ready,
                            gmm1_ready,
                            l1,
                            l0a,
                            l0b,
                            l0c,
                            gmm2_expert,
                            gmm2_begin,
                            gmm2_base,
                            gmm2_rows,
                            gmm2_first_tile,
                            gmm2_tiles,
                            worker,
                            workers,
                            gmm2_issued_count,
                            cube_slots,
                            cube_events,
                            cube_vec0_events,
                            cube_vec1_events,
                            _layout,
                            second=True,
                        )

    if tla.const_expr(producer):
        weight_prologue.end_prologue(vec0_events, cube_vec0_events)
    else:
        gmm.end_cube(cube_events, cube_vec0_events)
        gmm.end_completion(cube_vec1_events, cube_events.fix_done)
