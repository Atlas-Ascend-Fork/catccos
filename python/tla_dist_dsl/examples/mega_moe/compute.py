# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""AIC 与 AIV0 重放相同的 wave 顺序，共用一套 L1/L0 和权重事件。"""

from catlass import tla

from examples.mega_moe import gmm, protocol, schedule, weight_prologue
from examples.mega_moe.layouts import FusedLayout


@tla.jit
def compute_gmm_slice(
    data,
    scales,
    weight_scales,
    output,
    input_ready,
    output_ready,
    l1,
    l0a,
    l0b,
    l0c,
    events,
    cube,
    expert,
    begin,
    base,
    rows,
    first,
    tiles,
    worker,
    workers,
    sequence,
    second: tla.Constexpr[bool],
    _layout: FusedLayout,
):
    gmm.begin_cube_slice(cube, events)
    bslot, aslot, sslot, l0slot = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    for tile in tla.range(first, tiles, workers):
        if tla.const_expr(second):
            m, n, am, an = schedule.block_coord(tile, (rows + 255) // 256, rows, _layout.dispatch.hidden)
            target = tla.Int32(_layout.gmm1_tiles_per_m)
        else:
            m, n, am, an = schedule.block_coord(
                tile,
                (rows + 255) // 256,
                rows,
                _layout.intermediate,
                _layout.gmm1_tile_n,
            )
            target = am
        index = expert * _layout.dispatch.ready_stride + (begin + m) // 256 * _layout.dispatch.ready_words
        ready_ptr = input_ready.ptr_with_coord + index
        ready = tla.arch.load_bypass_dcache(ready_ptr)
        while ready != target:
            protocol.poll_backoff()
            ready = tla.arch.load_bypass_dcache(ready_ptr)
        if tla.const_expr(not second and _layout.decode):
            an *= 2
        ka, kb = gmm.make_a8w4_k_plan(am, an, rows)
        if tla.const_expr(second):
            bslot, aslot, sslot, l0slot = gmm.compute_projection(
                data,
                scales,
                weight_scales,
                output,
                l1,
                l0a,
                l0b,
                l0c,
                expert,
                base + begin + m,
                n,
                am,
                an,
                ka,
                kb,
                bslot,
                aslot,
                sslot,
                l0slot,
                events,
                cube,
                _layout.gmm2,
            )
        else:
            for projection in tla.range(0, 1 if _layout.decode else 2, 1):
                bslot, aslot, sslot, l0slot = gmm.compute_projection(
                    data,
                    scales,
                    weight_scales,
                    output,
                    l1,
                    l0a,
                    l0b,
                    l0c,
                    expert,
                    base + begin + m,
                    2 * n if _layout.decode else n + projection * _layout.intermediate,
                    am,
                    an,
                    ka,
                    kb,
                    bslot,
                    aslot,
                    sslot,
                    l0slot,
                    events,
                    cube,
                    _layout.gmm1,
                )
            tla.set_flag(cube.written)
            tla.wait_flag(cube.written)
            sequence += 1
            tla.arch.store_bypass_dcache(
                output_ready.ptr_with_coord + worker * _layout.dispatch.ready_words,
                sequence,
            )
    gmm.end_cube_slice(cube)
    if tla.const_expr(second):
        tla.set_flag(cube.written)
        tla.wait_flag(cube.written)
        gmm.publish_slice(output_ready, expert, begin, _layout.dispatch)
    return sequence


@tla.jit
def produce_weight_slice(
    weights,
    ub,
    l1,
    events,
    expert,
    rows,
    first,
    tiles,
    workers,
    second: tla.Constexpr[bool],
    _layout: FusedLayout,
):
    weight_prologue.begin_prologue_slice(events)
    slot, ubslot = tla.Int32(0), tla.Int32(0)
    for tile in tla.range(first, tiles, workers):
        if tla.const_expr(second):
            _m, n, am, an = schedule.block_coord(tile, (rows + 255) // 256, rows, _layout.dispatch.hidden)
        else:
            _m, n, am, an = schedule.block_coord(
                tile,
                (rows + 255) // 256,
                rows,
                _layout.intermediate,
                _layout.gmm1_tile_n,
            )
        if tla.const_expr(not second and _layout.decode):
            an *= 2
        _ka, kb = gmm.make_a8w4_k_plan(am, an, rows)
        if tla.const_expr(second):
            slot, ubslot = weight_prologue.produce_weight_projection(
                weights,
                ub,
                l1,
                expert,
                n,
                an,
                kb,
                slot,
                ubslot,
                events,
                _layout.gmm2,
            )
        else:
            for projection in tla.range(0, 1 if _layout.decode else 2, 1):
                slot, ubslot = weight_prologue.produce_weight_projection(
                    weights,
                    ub,
                    l1,
                    expert,
                    2 * n if _layout.decode else n + projection * _layout.intermediate,
                    an,
                    kb,
                    slot,
                    ubslot,
                    events,
                    _layout.gmm1,
                )
    weight_prologue.end_prologue_slice(events)


@tla.jit
def run_waves(
    data,
    scales,
    weight1,
    scale1,
    gate_up,
    dispatch_ready,
    gmm1_ready,
    quant_data,
    quant_scales,
    weight2,
    scale2,
    gmm2_output,
    quant_ready,
    gmm2_ready,
    prefix,
    ub,
    l1,
    l0a,
    l0b,
    l0c,
    events,
    cube,
    worker,
    workers,
    producer: tla.Constexpr[bool],
    _layout: FusedLayout,
):
    # 两条独立专家游标；每次只消费一个 wave，无随 B 增长的任务队列。
    e1, t1, r1, n1 = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(-1)
    e2, t2, r2, n2 = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(-1)
    start1, start2, sequence, wave = (
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
    )
    se, sb, base, rows = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    first, tiles, valid = tla.Int32(0), tla.Int32(0), tla.Int32(0)
    experts = _layout.dispatch.experts_per_rank
    budget = _layout.dispatch.m_groups_per_wave
    while e1 < experts or e2 < experts:
        used = tla.Int32(0)
        while e1 < experts and used < budget:
            e1, t1, r1, n1, used, _wave, se, sb, base, rows, valid = schedule.plan_next_expert_slice(
                prefix,
                worker,
                e1,
                t1,
                r1,
                n1,
                used,
                wave,
                _layout,
            )
            if valid == 1:
                tiles = (rows + 255) // 256 * _layout.gmm1_tiles_per_m
                first, start1 = schedule.first_owned_tile(worker, workers, start1, tiles)
                if first < tiles:
                    if tla.const_expr(producer):
                        produce_weight_slice(
                            weight1,
                            ub,
                            l1,
                            events,
                            se,
                            rows,
                            first,
                            tiles,
                            workers,
                            False,
                            _layout,
                        )
                    else:
                        sequence = compute_gmm_slice(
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
                            events,
                            cube,
                            se,
                            sb,
                            base,
                            rows,
                            first,
                            tiles,
                            worker,
                            workers,
                            sequence,
                            False,
                            _layout,
                        )
        # B>=4096: G1(0), G1(1), G2(0), G1(2), G2(1), ..., G2(last)。
        # 最后一轮没有 GMM1，继续消费末 wave；只有一波时也正确收尾。
        run_second = tla.Int32(1)
        if tla.const_expr(_layout.gmm2_lag):  # noqa: SIM102 - 编译期分支包含运行时判断
            if wave == 0 and e1 < experts:
                run_second = tla.Int32(0)
        if run_second == 1:
            used = tla.Int32(0)
            while e2 < experts and used < budget:
                e2, t2, r2, n2, used, _wave, se, sb, base, rows, valid = schedule.plan_next_expert_slice(
                    prefix,
                    worker,
                    e2,
                    t2,
                    r2,
                    n2,
                    used,
                    wave,
                    _layout,
                )
                if valid == 1:
                    tiles = (rows + 255) // 256 * ((_layout.dispatch.hidden + 255) // 256)
                    first, start2 = schedule.first_owned_tile(workers - 1 - worker, workers, start2, tiles)
                    if first < tiles:
                        if tla.const_expr(producer):
                            produce_weight_slice(
                                weight2,
                                ub,
                                l1,
                                events,
                                se,
                                rows,
                                first,
                                tiles,
                                workers,
                                True,
                                _layout,
                            )
                        else:
                            sequence = compute_gmm_slice(
                                quant_data,
                                quant_scales,
                                scale2,
                                gmm2_output,
                                quant_ready,
                                gmm2_ready,
                                l1,
                                l0a,
                                l0b,
                                l0c,
                                events,
                                cube,
                                se,
                                sb,
                                base,
                                rows,
                                first,
                                tiles,
                                worker,
                                workers,
                                sequence,
                                True,
                                _layout,
                            )
        wave += 1
