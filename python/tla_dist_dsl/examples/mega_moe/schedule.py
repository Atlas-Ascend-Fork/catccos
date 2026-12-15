# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Wave 预算、专家切片游标与 tile 分配。"""

from __future__ import annotations

from dataclasses import dataclass

from catlass import tla

from examples.mega_moe.constants import GMM_TILE_M
from examples.mega_moe.layouts import FusedLayout

from examples.mega_moe.policy import default_m_groups_per_wave as default_m_groups_per_wave


@dataclass(frozen=True)
class ExpertSliceCursor:
    expert: tla.Int32
    token: tla.Int32
    global_row: tla.Int32
    expert_rows: tla.Int32  # -1 表示需加载当前专家的行数
    used_m_blocks: tla.Int32
    wave: tla.Int32


@tla.jit
def initial_expert_cursor():
    return ExpertSliceCursor(
        expert=tla.Int32(0),
        token=tla.Int32(0),
        global_row=tla.Int32(0),
        expert_rows=tla.Int32(-1),
        used_m_blocks=tla.Int32(0),
        wave=tla.Int32(0),
    )


@tla.jit
def refresh_expert_counts(expert_counts: tla.Tensor, worker, experts: tla.Constexpr[int]):
    """Invalidate this worker's read-only count row after the MTE3 writer publishes count_ready."""
    row = expert_counts.ptr_with_coord + worker.to(tla.Int64) * expert_counts.origin_shape[1].to(tla.Int64)
    counts_per_cacheline = 64 // 4
    for offset in tla.range(0, experts - 1, counts_per_cacheline):
        tla.arch.dcci_cacheline(row + offset)
    # The 32-byte row alignment may leave the last few counts on a separate cache line.
    tla.arch.dcci_cacheline(row + (experts - 1))


@tla.jit
def owned_rows(worker, workers, wave, global_start, rows):
    """通信 slice 按 wave 和全局起点轮转 owner，返回 slice 内偏移与行数。"""
    logical = (worker + 2 * workers - wave % workers - global_start % workers) % workers
    begin = logical * (rows // workers) + min(logical, rows % workers)
    count = rows // workers
    if logical < rows % workers:
        count += 1
    return begin, count


@tla.jit
def plan_next_expert_slice(
    expert_counts: tla.Tensor,
    worker,
    cursor: ExpertSliceCursor,
    _layout: FusedLayout,
):
    """推进专家游标，返回当前切片及更新后的扫描状态。"""
    expert, token = cursor.expert, cursor.token
    global_row, expert_rows = cursor.global_row, cursor.expert_rows
    used, wave = cursor.used_m_blocks, cursor.wave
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
            expert_rows = expert_counts[worker, expert]
        if token >= expert_rows:
            expert += 1
            token = tla.Int32(0)
            expert_rows = tla.Int32(-1)
        else:
            se, sbegin, sbase = expert, token, global_row - token
            count = min(expert_rows - token, (_layout.dispatch.m_groups_per_wave - used) * GMM_TILE_M)
            used += (count + (GMM_TILE_M - 1)) // GMM_TILE_M
            token += count
            global_row += count
            if token == expert_rows:
                expert += 1
                token = tla.Int32(0)
                expert_rows = tla.Int32(-1)
            valid = tla.Int32(1)
    return ExpertSliceCursor(expert, token, global_row, expert_rows, used, wave), se, sbegin, sbase, count, valid


@tla.jit
def first_owned_tile(worker, workers, start_block, tile_count):
    # 无本地 tile 时也必须推进轮转起点。
    first = (worker + workers - start_block) % workers
    next_start = (start_block + tile_count) % workers
    return first, next_start


@tla.jit
def block_coord(index, rows, columns: tla.Constexpr[int], tile_n: tla.Constexpr[int] = 256):
    """按 GemmIdentityBlockSwizzle<3,0> 映射 tile 坐标，columns 为输出宽度。"""
    m_tiles = (rows + (GMM_TILE_M - 1)) // GMM_TILE_M
    nt = tla.Int32((columns + tile_n - 1) // tile_n)
    group = index // (3 * nt)
    group_rows = min(3, m_tiles - group * 3)
    inner = index % (3 * nt)
    m = (group * 3 + inner % group_rows) * GMM_TILE_M
    ni = inner // group_rows
    if group % 2 == 1:
        ni = nt - ni - 1
    n = ni * tile_n
    return m, n, min(GMM_TILE_M, rows - m), min(tile_n, columns - n)


@tla.jit
def next_owned_slice(
    expert_counts: tla.Tensor,
    worker,
    workers,
    cursor: ExpertSliceCursor,
    start_block,
    _layout: FusedLayout,
    tiles_per_m: tla.Constexpr[int],
    stop_at_wave_end: tla.Constexpr[bool] = False,
):
    """查找本 worker 的下一切片，可在本轮扫描的 wave 预算用完时停止。"""
    se, sbegin, sbase, count, tiles, next_tile, valid = (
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
        cursor, se, sbegin, sbase, count, has_slice = plan_next_expert_slice(expert_counts, worker, cursor, _layout)
        if has_slice == 0:
            scanning = tla.Int32(0)
        else:
            m_tiles = (count + (GMM_TILE_M - 1)) // GMM_TILE_M
            tiles = m_tiles * tiles_per_m
            next_tile, start_block = first_owned_tile(worker, workers, start_block, tiles)
            if next_tile < tiles:
                scanning, valid = tla.Int32(0), tla.Int32(1)
            elif tla.const_expr(stop_at_wave_end):  # noqa: SIM102 - 编译期分支包含运行时判断
                if cursor.used_m_blocks == _layout.dispatch.m_groups_per_wave:
                    scanning = tla.Int32(0)
    return (
        cursor,
        start_block,
        se,
        sbegin,
        sbase,
        count,
        tiles,
        next_tile,
        valid,
    )
