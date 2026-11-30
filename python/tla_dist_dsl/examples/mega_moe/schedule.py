# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Wave 预算、专家切片游标与 tile 分配。"""

from __future__ import annotations

from catlass import tla

from examples.mega_moe.constants import SMALL_BATCH_MAX_TOKENS
from examples.mega_moe.layouts import FusedLayout


def default_m_groups_per_wave(hidden: int, intermediate: int, workers: int, tokens: int = 257) -> int:
    """forward.cpp 按实际 B 选择 routed A8W4 wave 预算。"""
    if min(hidden, intermediate, workers) <= 0:
        raise ValueError("shape and workers must be positive")
    gmm1_tiles = (2 * intermediate + 255) // 256
    if tokens <= SMALL_BATCH_MAX_TOKENS:
        return (2 * workers + gmm1_tiles - 1) // gmm1_tiles
    gmm2_tiles = (hidden + 255) // 256
    return max(
        (4 * workers + gmm1_tiles - 1) // gmm1_tiles,
        (workers + gmm2_tiles - 1) // gmm2_tiles,
    )


@tla.jit
def prefix_value(prefix: tla.Tensor, worker, index):
    offset = worker.to(tla.Int64) * prefix.origin_shape[1].to(tla.Int64) + index.to(tla.Int64)
    return tla.arch.load_bypass_dcache(prefix.ptr_with_coord + offset)


@tla.jit
def owned_rows(worker, workers, wave, global_start, rows):
    """通信 slice 按 wave 和全局起点轮转 owner，返回 slice 内偏移与行数。"""
    # 两次旋转之和可能超过 workers，保持被除数非负。
    logical = (worker + 2 * workers - wave % workers - global_start % workers) % workers
    begin = logical * (rows // workers) + min(logical, rows % workers)
    count = rows // workers
    if logical < rows % workers:
        count += 1
    return begin, count


@tla.jit
def plan_next_expert_slice(
    prefix: tla.Tensor,
    worker,
    expert,
    token,
    global_row,
    expert_rows,  # -1 表示需加载专家行数
    used,  # 当前 wave 已用的 M256 块数
    wave,
    _layout: FusedLayout,
):
    """推进专家游标，返回当前切片及更新后的扫描状态。"""
    if used == _layout.dispatch.m_groups_per_wave:
        used = tla.Int32(0)
        wave += 1
    se, sbegin, sbase, count, valid = (
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
    )
    while expert < _layout.dispatch.experts_per_rank and valid == 0:
        if expert_rows < 0:
            raw_end = prefix_value(prefix, worker, (expert + 1) * _layout.dispatch.world - 1)
            expert_rows = min(raw_end, _layout.dispatch.max_output) - global_row
        if token >= expert_rows:
            expert += 1
            token = tla.Int32(0)
            expert_rows = tla.Int32(-1)
        else:
            se, sbegin, sbase = expert, token, global_row - token
            count = min(expert_rows - token, (_layout.dispatch.m_groups_per_wave - used) * 256)
            used += (count + 255) // 256
            token += count
            global_row += count
            if token == expert_rows:
                expert += 1
                token = tla.Int32(0)
                expert_rows = tla.Int32(-1)
            valid = tla.Int32(1)
    return (
        expert,
        token,
        global_row,
        expert_rows,
        used,
        wave,
        se,
        sbegin,
        sbase,
        count,
        valid,
    )


@tla.jit
def first_owned_tile(worker, workers, start_block, tile_count):
    # 无本地 tile 时也必须推进轮转起点。
    first = (worker + workers - start_block) % workers
    next_start = (start_block + tile_count) % workers
    return first, next_start


@tla.jit
def block_coord(index, mt, rows, columns: tla.Constexpr[int], tile_n: tla.Constexpr[int] = 256):
    """按 GemmIdentityBlockSwizzle<3,0> 映射 tile 坐标，columns 为输出宽度。"""
    nt = tla.Int32((columns + tile_n - 1) // tile_n)
    group = index // (3 * nt)
    group_rows = min(3, mt - group * 3)
    inner = index % (3 * nt)
    m = (group * 3 + inner % group_rows) * 256
    ni = inner // group_rows
    if group % 2 == 1:
        ni = nt - ni - 1
    n = ni * tile_n
    return m, n, min(256, rows - m), min(tile_n, columns - n)


@tla.jit
def next_owned_slice(
    prefix: tla.Tensor,
    worker,
    workers,
    expert,
    token,
    global_row,
    expert_rows,
    used,
    wave,
    start_block,
    _layout: FusedLayout,
):
    """跳过本 worker 无 tile 的切片，保持轮转顺序。"""
    se, sbegin, sbase, count, mt, tiles, next_tile, valid = (
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
    )
    scanning = tla.Int32(1)
    while scanning == 1:
        (
            expert,
            token,
            global_row,
            expert_rows,
            used,
            wave,
            se,
            sbegin,
            sbase,
            count,
            has_slice,
        ) = plan_next_expert_slice(
            prefix,
            worker,
            expert,
            token,
            global_row,
            expert_rows,
            used,
            wave,
            _layout,
        )
        if has_slice == 0:
            scanning = tla.Int32(0)
        else:
            mt = (count + 255) // 256
            tiles = mt * _layout.gmm1_tiles_per_m
            next_tile, start_block = first_owned_tile(worker, workers, start_block, tiles)
            if next_tile < tiles:
                scanning, valid = tla.Int32(0), tla.Int32(1)
    return (
        expert,
        token,
        global_row,
        expert_rows,
        used,  # 当前 wave 已用的 M256 块数
        wave,
        start_block,
        se,
        sbegin,
        sbase,
        count,
        mt,
        tiles,
        next_tile,
        valid,
    )
