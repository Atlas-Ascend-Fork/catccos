# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""AIV0 展开 FP4 权重、转换布局并写入 L1。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import catccos  # noqa: F401

# isort: split
from catlass import tla

from examples.mega_moe.constants import L1_B_BASE, L1_B_SLOTS, L1_STAGE_BYTES
from examples.mega_moe.layouts import GmmLayout, make_a8w4_k_plan
from examples.mega_moe.protocol import set_cross_core_flag, set_event, wait_cross_core_flag, wait_event


@dataclass(frozen=True)
class Vector0Events:
    input_free: tuple[Any, ...]
    input_loaded: tuple[Any, ...]
    output_free: tuple[Any, ...]
    output_computed: tuple[Any, ...]


@dataclass(frozen=True)
class CubeVector0Events:
    l1b_free: tuple[Any, ...]
    l1b_ready: tuple[Any, ...]


@tla.jit
def begin_prologue(vec0_events: Vector0Events):
    for index in tla.range_constexpr(3):
        tla.set_flag(vec0_events.input_free[index])
    for index in tla.range_constexpr(2):
        tla.set_flag(vec0_events.output_free[index])


@tla.jit
def end_prologue(vec0_events: Vector0Events, cube_vec0_events: CubeVector0Events):
    for index in tla.range_constexpr(3):
        tla.wait_flag(vec0_events.input_free[index])
    for index in tla.range_constexpr(2):
        tla.wait_flag(vec0_events.output_free[index])
    for index in tla.range_constexpr(L1_B_SLOTS):
        tla.cross_core_wait_flag(cube_vec0_events.l1b_free[index], tla.pipes.MTE3, aiv_id=0)


@tla.jit
def load_fp4_tile(
    src: tla.Pointer,
    dst: tla.Pointer,
    columns,
    k_offset,
    actual_k,
    window_k,
    small_slice: tla.Bool,
):
    """按 GM 中的 N128 panel 布局，将当前 K 切片紧凑地搬入 UB。"""
    for column in tla.range(0, columns, 128):
        width = min(128, columns - column)
        bytes_per_k = width // 2
        size = actual_k * bytes_per_k
        src_offset = window_k * (column // 2) + k_offset * bytes_per_k
        dst_offset = actual_k * (column // 2)
        layout = tla.make_layout(tla.make_shape(size), tla.make_stride(1), layoutTag=tla.arch.RowMajor)
        source = tla.make_tensor(src + src_offset, layout)
        target = tla.make_tensor(dst + dst_offset, layout)
        if small_slice:
            tla.copy(target, source, cache_policy=tla.params.CachePolicy.DISABLE)
        else:
            tla.copy(target, source)


@tla.jit
def expand_vectors(
    packed: tla.Tensor,
    expanded: tla.Tensor,
    src_vector,
    dst_vector,
    shifts: tla.VectorSSA,
    mask: tla.MaskSSA,
    count: tla.Constexpr[int],
):
    values = ()
    for offset in tla.range_constexpr(count):
        segment = tla.tile_view(packed, tla.make_shape(128), tla.make_coord(src_vector + offset))
        values += (segment.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_US_B8)),)
    for offset in tla.range_constexpr(count):
        bits = tla.bitwise_and(
            tla.shift_right(tla.shift_left(values[offset], shifts), 2),
            tla.full(-100, tla.Int8),
        )
        tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((dst_vector + offset) * 2)).store(bits, mask=mask)


@tla.jit
def expand_fp4_to_fp8(
    input_ptr: tla.Pointer,
    output_ptr: tla.Pointer,
    actual_k,
    columns,
) -> None:
    """将 FP4 展开为 FP4/64 的 E4M3，按 K32 优先的 NZ 顺序交错写入 UB。"""
    packed = tla.make_tensor(input_ptr, tla.make_layout(tla.make_shape(32768), tla.make_stride(1)))
    expanded = tla.make_tensor(output_ptr, tla.make_layout(tla.make_shape(2 * 65536), tla.make_stride(1)))
    vectors_per_row = columns // 8
    k_blocks = actual_k // 32
    with tla.vec.func(mode="simd"):
        all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)
        shifts = tla.full(4, tla.Int16).bitcast(tla.Int8)
        if columns <= 128:
            # An N64/N128 panel is already in NZ order. Load two independent
            # vectors before decoding either one to overlap the UB reads.
            for group in tla.range(0, actual_k * columns // 512, 1):
                expand_vectors(packed, expanded, group * 2, group * 2, shifts, all_lanes, 2)
        elif columns == 256:
            for block in tla.range(0, k_blocks, 1):
                for panel in tla.range(0, 2, 1):
                    src_vector_base = (panel * k_blocks + block) * 16
                    dst_vector_base = (block * 2 + panel) * 16
                    for part in tla.range(0, 16, 1):
                        expand_vectors(
                            packed,
                            expanded,
                            src_vector_base + part,
                            dst_vector_base + part,
                            shifts,
                            all_lanes,
                            1,
                        )
        else:
            for block in tla.range(0, k_blocks, 1):
                dst_block_vector_base = block * vectors_per_row
                for panel in tla.range(0, columns, 128):
                    width = min(128, columns - panel) // 8
                    src_vector_base = panel // 8 * k_blocks + block * width
                    for part in tla.range(0, width, 1):
                        expand_vectors(
                            packed,
                            expanded,
                            src_vector_base + part,
                            dst_block_vector_base + panel // 8 + part,
                            shifts,
                            all_lanes,
                            1,
                        )


@tla.jit
def copy_expanded_to_l1(output_ptr: tla.Pointer, l1_ptr: tla.Pointer, vectors) -> None:
    """每个向量占 8 行 × 32 B，UB 中的向量间距为 512 B，L1 中紧排为 256 B。"""
    ub_layout = tla.make_layout_with_tag((8, vectors * 32), tla.Int8, tla.arch.zN)
    l1_layout = tla.make_layout(
        ub_layout.shape,
        tla.make_stride((32, 512), (1, 256)),
        origin_shape=ub_layout.origin_shape,
        layoutTag=tla.arch.zN,
    )
    tla.copy(tla.make_tensor(l1_ptr, l1_layout), tla.make_tensor(output_ptr, ub_layout))


@tla.jit
def produce_weight_projection(
    weights: tla.Tensor,
    ub_ptr: tla.Pointer,
    l1_ptr: tla.Pointer,
    expert,
    column,
    actual_m,
    actual_n,
    small_slice: tla.Bool,
    slots: tuple[tla.Int32, tla.Int32, tla.Int32],
    vec0_events: Vector0Events,
    cube_vec0_events: CubeVector0Events,
    _layout: GmmLayout,
):
    """按 K 窗口、N panel 顺序投递最多 64 KiB 的 L1 B 槽。"""
    l1_slot, input_slot, output_slot = slots
    l1_tile_k, l1b_tile_n, _l0_tile_k = make_a8w4_k_plan(actual_m)
    expert_offset = expert.to(tla.Int64) * tla.Int64(_layout.weight_stride)
    tile_offset = expert_offset + column.to(tla.Int64) * tla.Int64(_layout.k // 2)
    for k in tla.range(0, _layout.k, l1_tile_k):
        actual_k = min(l1_tile_k, _layout.k - k)
        window = k // 512 * 512
        window_k = min(512, _layout.k - window)
        window_offset = tile_offset + window.to(tla.Int64) * (actual_n // 2).to(tla.Int64)
        for local_n in tla.range(0, actual_n, l1b_tile_n):
            columns = min(l1b_tile_n, actual_n - local_n)
            input_ptr = ub_ptr + input_slot * 32768
            # The two output slots use alternating 256-byte vectors.
            output_ptr = ub_ptr + 96 * 1024 + output_slot * 256
            wait_event(input_slot, vec0_events.input_free)
            source = weights.ptr + window_offset + (local_n * (window_k // 2)).to(tla.Int64)
            load_fp4_tile(source, input_ptr, columns, k - window, actual_k, window_k, small_slice)
            set_event(input_slot, vec0_events.input_loaded)
            wait_event(input_slot, vec0_events.input_loaded)
            wait_event(output_slot, vec0_events.output_free)
            expand_fp4_to_fp8(input_ptr, output_ptr, actual_k, columns)
            set_event(output_slot, vec0_events.output_computed)
            set_event(input_slot, vec0_events.input_free)
            wait_cross_core_flag(l1_slot, cube_vec0_events.l1b_free, tla.pipes.MTE3, aiv_id=0)
            wait_event(output_slot, vec0_events.output_computed)
            l1_tile = l1_ptr + L1_B_BASE + l1_slot * L1_STAGE_BYTES
            vectors = actual_k * columns // 256
            copy_expanded_to_l1(output_ptr, l1_tile, vectors)
            set_cross_core_flag(l1_slot, cube_vec0_events.l1b_ready, tla.pipes.MTE3, aiv_id=0)
            set_event(output_slot, vec0_events.output_free)
            l1_slot = (l1_slot + 1) % L1_B_SLOTS
            input_slot = (input_slot + 1) % 3
            output_slot = 1 - output_slot
    return l1_slot, input_slot, output_slot
