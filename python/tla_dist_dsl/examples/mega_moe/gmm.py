# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""GMM1/GMM2 共用的 AIC MX 投影、BF16 写回与 slice 完成通知。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import catccos  # noqa: F401

# isort: split
from catlass import tla

from examples.mega_moe import protocol
from examples.mega_moe.constants import (
    ACTIVATION_L2_HINT,
    GMM_TILE_M,
    L0_STAGE_BYTES,
    L1_A_SLOTS,
    L1_B_BASE,
    L1_B_SLOTS,
    L1_SCALE_A_BASE,
    L1_SCALE_B_BASE,
    L1_SCALE_BYTES,
    L1_SCALE_SLOTS,
    L1_STAGE_BYTES,
)
from examples.mega_moe.layouts import DispatchLayout, GmmLayout, make_a8w4_k_plan
from examples.mega_moe.weight_prologue import CubeVector0Events


@dataclass(frozen=True)
class CubeEvents:
    l1a_free: tuple[Any, ...]
    l1s_free: tuple[Any, ...]
    l1_loaded: Any
    l0a_free: tuple[Any, ...]
    l0b_free: tuple[Any, ...]
    l0_loaded: Any
    fix_done: Any
    l1b_free: tuple[Any, Any] | None = None


@dataclass(frozen=True)
class CubeVector1Events:
    gmm1_ready: tuple[Any, Any]
    gmm1_free: tuple[Any, Any]
    gmm2_ready: Any
    gmm2_free: Any


@tla.jit
def begin_cube(cube_events: CubeEvents, cube_vec0_events: CubeVector0Events | None):
    if tla.const_expr(cube_vec0_events is not None):
        for slot in tla.range_constexpr(L1_B_SLOTS):
            tla.cross_core_set_flag(cube_vec0_events.l1b_free[slot], tla.pipes.MTE1, aiv_id=0)
    elif tla.const_expr(cube_events.l1b_free is not None):
        for slot in tla.range_constexpr(2):
            tla.set_flag(cube_events.l1b_free[slot])
    for slot in tla.range_constexpr(L1_A_SLOTS):
        tla.set_flag(cube_events.l1a_free[slot])
    for slot in tla.range_constexpr(L1_SCALE_SLOTS):
        tla.set_flag(cube_events.l1s_free[slot])
        tla.set_flag(cube_events.l0a_free[slot])
        tla.set_flag(cube_events.l0b_free[slot])


@tla.jit
def end_cube(cube_events: CubeEvents, cube_vec0_events: CubeVector0Events | None):
    if tla.const_expr(cube_vec0_events is None and cube_events.l1b_free is not None):
        for slot in tla.range_constexpr(2):
            tla.wait_flag(cube_events.l1b_free[slot])
    for slot in tla.range_constexpr(L1_A_SLOTS):
        tla.wait_flag(cube_events.l1a_free[slot])
    for slot in tla.range_constexpr(L1_SCALE_SLOTS):
        tla.wait_flag(cube_events.l1s_free[slot])
        tla.wait_flag(cube_events.l0a_free[slot])
        tla.wait_flag(cube_events.l0b_free[slot])


@tla.jit
def begin_completion(cube_vec1_events: CubeVector1Events):
    tla.cross_core_set_flag(cube_vec1_events.gmm1_free[0], tla.pipes.MTE3, aiv_id=1)
    tla.cross_core_set_flag(cube_vec1_events.gmm1_free[1], tla.pipes.MTE3, aiv_id=1)
    tla.cross_core_set_flag(cube_vec1_events.gmm2_free, tla.pipes.SCALAR, aiv_id=1)


@tla.jit
def end_completion(cube_vec1_events: CubeVector1Events, fix_done):
    tla.cross_core_wait_flag(cube_vec1_events.gmm1_free[0], tla.pipes.FIX, aiv_id=1)
    tla.cross_core_wait_flag(cube_vec1_events.gmm1_free[1], tla.pipes.FIX, aiv_id=1)
    tla.cross_core_wait_flag(cube_vec1_events.gmm2_free, tla.pipes.FIX, aiv_id=1)
    tla.set_flag(fix_done)
    tla.wait_flag(fix_done)


@tla.jit
def load_l1a(data, l1_a, row, k, actual_m, actual_k, l1a_slot, l1a_free, _layout: GmmLayout):
    protocol.wait_event(l1a_slot, l1a_free)
    gm_a = tla.make_tensor(
        tla.recast_ptr(
            data.ptr + tla.Int64(ACTIVATION_L2_HINT) + row.to(tla.Int64) * tla.Int64(_layout.k) + k.to(tla.Int64),
            dtype=tla.Float8E4M3FN,
        ),
        tla.make_layout(
            tla.make_shape(actual_m, actual_k),
            tla.make_stride(_layout.k, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(l1_a, gm_a)


@tla.jit
def load_l1b(weight, l1_ptr, k, n, actual_k, actual_n, l1b_tile_n, l1b_slot, l1b_free):
    """每个 K 窗口预留两个相邻的 B 槽，供最多两个 N 半块使用。"""
    protocol.wait_event(l1b_slot // 2, l1b_free)
    for n_offset in tla.range(0, actual_n, l1b_tile_n):
        width = min(l1b_tile_n, actual_n - n_offset)
        l1_b = tla.make_tensor(
            tla.recast_ptr(
                l1_ptr + L1_B_BASE + (l1b_slot + n_offset // l1b_tile_n) * L1_STAGE_BYTES,
                dtype=tla.Float8E4M3FN,
            ),
            tla.make_layout_with_tag((actual_k, width), tla.Float8E4M3FN, tla.arch.nZ),
        )
        gm_b = tla.get_tile(weight, tla.make_coord(k, n + n_offset), tla.make_shape(actual_k, width))
        tla.copy(l1_b, gm_b)


@tla.jit
def compute_projection(
    data: tla.Tensor,
    weight: tla.Tensor | None,
    scales: tla.Tensor,
    weight_scales: tla.Tensor,
    output: tla.Tensor,
    l1_ptr: tla.Pointer,
    l0a_ptr: tla.Pointer,
    l0b_ptr: tla.Pointer,
    l0c_ptr: tla.Pointer,
    expert,
    input_row,
    output_row,
    column,
    actual_m,
    actual_n,
    slots,
    cube_vec0_events: CubeVector0Events | None,
    cube_events: CubeEvents,
    _layout: GmmLayout,
):
    """M≤128 时重用 A，分别累加和写回两个 N128 半块。"""
    l1b_slot, l1a_slot, l1s_slot, l0a_slot, l0b_slot = slots
    l1_tile_k, l1b_tile_n, l0_tile_k = make_a8w4_k_plan(actual_m)
    if tla.const_expr(weight is not None):
        # A short shared FP8 N panel fits in one K256 L1 slot.
        if (actual_n > 128) & (actual_n < 256):
            l1_tile_k, l1b_tile_n, l0_tile_k = tla.Int32(256), tla.Int32(256), tla.Int32(128)
    zero = actual_m - actual_m
    gm_sa = tla.make_tensor(
        tla.recast_ptr(
            scales.ptr + tla.Int64(ACTIVATION_L2_HINT) + input_row.to(tla.Int64) * tla.Int64(_layout.scale_groups),
            dtype=tla.Float8E8M0,
        ),
        tla.make_layout(
            tla.make_shape((1, actual_m), (2, _layout.scale_groups // 2)),
            tla.make_stride((zero, _layout.scale_groups), (1, 2)),
            origin_shape=tla.make_shape(actual_m, _layout.scale_groups),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    if tla.const_expr(weight is not None):
        # Shared FP8 scale pairs are planar [expert, N, K/64, 2].
        gm_sb = tla.make_tensor(
            tla.recast_ptr(
                weight_scales.ptr
                + (expert.to(tla.Int64) * tla.Int64(_layout.n) + column.to(tla.Int64))
                * tla.Int64(_layout.scale_groups),
                dtype=tla.Float8E8M0,
            ),
            tla.make_layout(
                tla.make_shape((2, _layout.scale_groups // 2), (1, actual_n)),
                tla.make_stride((1, 2), (zero, _layout.scale_groups)),
                origin_shape=tla.make_shape(_layout.scale_groups, actual_n),
                layoutTag=tla.arch.ColMajorMxScaleB,
            ),
        )
    else:
        # N 能被 256 整除时，路由专家的 B scale 在 GM 中按 [expert, N/256, K/64, 256, 2] 排布。
        # 尾块按剩余列数紧凑存放，因此沿 K 移到下一对 scale 分组的步长为 actual_n * 2。
        gm_sb = tla.make_tensor(
            tla.recast_ptr(
                weight_scales.ptr
                + expert.to(tla.Int64) * tla.Int64(_layout.weight_scale_stride)
                + column.to(tla.Int64) * tla.Int64(_layout.scale_groups),
                dtype=tla.Float8E8M0,
            ),
            tla.make_layout(
                tla.make_shape((2, _layout.scale_groups // 2), (1, actual_n)),
                tla.make_stride((1, actual_n * 2), (zero, 2)),
                origin_shape=tla.make_shape(_layout.scale_groups, actual_n),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )
    for k in tla.range(0, _layout.k, l1_tile_k):
        actual_k = min(l1_tile_k, _layout.k - k)
        k_scale_start = k // 2048 * 2048
        scale_groups = min(2048, _layout.k - k_scale_start) // 32
        l1_a = tla.make_tensor(
            tla.recast_ptr(l1_ptr + l1a_slot * L1_STAGE_BYTES, dtype=tla.Float8E4M3FN),
            tla.make_layout_with_tag((actual_m, actual_k), tla.Float8E4M3FN, tla.arch.zN),
        )
        l1_sa = tla.make_tensor(
            tla.recast_ptr(l1_ptr + L1_SCALE_A_BASE + l1s_slot * L1_SCALE_BYTES, dtype=tla.Float8E8M0),
            tla.make_layout_with_tag((actual_m, scale_groups), tla.Float8E8M0, tla.arch.zZMxScale),
        )
        l1_sb = tla.make_tensor(
            tla.recast_ptr(l1_ptr + L1_SCALE_B_BASE + l1s_slot * L1_SCALE_BYTES, dtype=tla.Float8E8M0),
            tla.make_layout_with_tag((scale_groups, actual_n), tla.Float8E8M0, tla.arch.nNMxScale),
        )
        if k == k_scale_start:
            protocol.wait_event(l1s_slot, cube_events.l1s_free)
            tla.copy(
                l1_sa,
                tla.get_tile(gm_sa, tla.make_coord(0, k_scale_start // 32), tla.make_shape(actual_m, scale_groups)),
            )
            tla.copy(
                l1_sb,
                tla.get_tile(gm_sb, tla.make_coord(k_scale_start // 32, 0), tla.make_shape(scale_groups, actual_n)),
            )
        if k == 0:
            load_l1a(data, l1_a, input_row, k, actual_m, actual_k, l1a_slot, cube_events.l1a_free, _layout)
        b_chunks = (actual_n + l1b_tile_n - 1) // l1b_tile_n
        if tla.const_expr(weight is not None):
            if k == 0:
                load_l1b(weight, l1_ptr, k, column, actual_k, actual_n, l1b_tile_n, l1b_slot, cube_events.l1b_free)
        else:
            for wait_chunk in tla.range(0, b_chunks, 1):
                protocol.wait_cross_core_flag(
                    (l1b_slot + wait_chunk) % L1_B_SLOTS, cube_vec0_events.l1b_ready, tla.pipes.MTE1, aiv_id=0
                )
        # MTE1 等待 MTE2 搬完当前窗口的 A、scale 和直搬的 B。
        tla.set_flag(cube_events.l1_loaded)
        tla.wait_flag(cube_events.l1_loaded)
        next_k = k + actual_k
        if next_k < _layout.k:
            next_l1a_slot = (l1a_slot + 1) % L1_A_SLOTS
            next_actual_k = min(l1_tile_k, _layout.k - next_k)
            next_l1a = tla.make_tensor(
                tla.recast_ptr(l1_ptr + next_l1a_slot * L1_STAGE_BYTES, dtype=tla.Float8E4M3FN),
                tla.make_layout_with_tag((actual_m, next_actual_k), tla.Float8E4M3FN, tla.arch.zN),
            )
            load_l1a(
                data,
                next_l1a,
                input_row,
                next_k,
                actual_m,
                next_actual_k,
                next_l1a_slot,
                cube_events.l1a_free,
                _layout,
            )
            if tla.const_expr(weight is not None):
                load_l1b(
                    weight,
                    l1_ptr,
                    next_k,
                    column,
                    next_actual_k,
                    actual_n,
                    l1b_tile_n,
                    2 - l1b_slot,
                    cube_events.l1b_free,
                )
        for k_inner in tla.range(0, actual_k, l0_tile_k):
            actual_k_inner = min(l0_tile_k, actual_k - k_inner)
            scale_k = (k - k_scale_start + k_inner) // 32
            l0_a = tla.make_tensor(
                l0a_ptr + l0a_slot * L0_STAGE_BYTES,
                tla.make_layout_with_tag((actual_m, actual_k_inner), tla.Float8E4M3FN, tla.arch.zN),
            )
            protocol.wait_event(l0a_slot, cube_events.l0a_free)
            tla.copy(
                l0_a,
                tla.get_tile(l1_a, tla.make_coord(0, k_inner), tla.make_shape(actual_m, actual_k_inner)),
                scale=tla.get_tile(l1_sa, tla.make_coord(0, scale_k), tla.make_shape(actual_m, actual_k_inner // 32)),
            )
            for chunk in tla.range(0, b_chunks, 1):
                n_offset = chunk * l1b_tile_n
                width = min(l1b_tile_n, actual_n - n_offset)
                l1_b = tla.make_tensor(
                    tla.recast_ptr(
                        l1_ptr + L1_B_BASE + ((l1b_slot + chunk) % L1_B_SLOTS) * L1_STAGE_BYTES,
                        dtype=tla.Float8E4M3FN,
                    ),
                    tla.make_layout_with_tag((actual_k_inner, width), tla.Float8E4M3FN, tla.arch.nZ),
                    coord=tla.make_coord(k_inner, 0),
                )
                l0_b = tla.make_tensor(
                    l0b_ptr + l0b_slot * L0_STAGE_BYTES,
                    tla.make_layout_with_tag((actual_k_inner, width), tla.Float8E4M3FN, tla.arch.nZ),
                )
                l0_c = tla.make_tensor(
                    l0c_ptr + chunk * (128 * 128),
                    tla.make_layout_with_tag((actual_m, width), tla.Float32, tla.arch.L0Clayout),
                )
                protocol.wait_event(l0b_slot, cube_events.l0b_free)
                tla.copy(
                    l0_b,
                    l1_b,
                    scale=tla.get_tile(
                        l1_sb, tla.make_coord(scale_k, n_offset), tla.make_shape(actual_k_inner // 32, width)
                    ),
                )
                tla.set_flag(cube_events.l0_loaded)
                tla.wait_flag(cube_events.l0_loaded)
                last = k + k_inner + actual_k_inner == _layout.k
                tla.mmad_mx(
                    l0_c,
                    l0_a,
                    l0_b,
                    init_c=(k == 0 and k_inner == 0),
                    unit_flag=3 if last else 2,
                    compute_order=tla.params.ComputeOrder.N_FIRST,
                )
                if last:
                    dst = tla.get_tile(
                        output, tla.make_coord(output_row, column + n_offset), tla.make_shape(actual_m, width)
                    )
                    if tla.const_expr(weight is not None):
                        params = tla.params.CopyL0C2DstParams(unit_flag=3)
                    else:
                        # 路由专家的 FP4 权重按原值的 1/64 展开为 FP8，在写回时补回倍率。
                        params = tla.params.CopyL0C2DstParams(
                            unit_flag=3,
                            quant_mode=tla.params.QuantMode.PER_TENSOR,
                            quant_scale=64.0,
                        )
                    tla.copy(dst, l0_c, params=params)
                protocol.set_event(l0b_slot, cube_events.l0b_free)
                l0b_slot = 1 - l0b_slot
            protocol.set_event(l0a_slot, cube_events.l0a_free)
            l0a_slot = 1 - l0a_slot
        if tla.const_expr(weight is not None):
            protocol.set_event(l1b_slot // 2, cube_events.l1b_free)
            l1b_slot = 2 - l1b_slot
        else:
            for release_chunk in tla.range(0, b_chunks, 1):
                protocol.set_cross_core_flag(
                    (l1b_slot + release_chunk) % L1_B_SLOTS, cube_vec0_events.l1b_free, tla.pipes.MTE1, aiv_id=0
                )
            l1b_slot = (l1b_slot + b_chunks) % L1_B_SLOTS
        protocol.set_event(l1a_slot, cube_events.l1a_free)
        l1a_slot = (l1a_slot + 1) % L1_A_SLOTS
        if next_k == _layout.k or next_k % 2048 == 0:
            protocol.set_event(l1s_slot, cube_events.l1s_free)
            l1s_slot = L1_SCALE_SLOTS - 1 - l1s_slot
    return l1b_slot, l1a_slot, l1s_slot, l0a_slot, l0b_slot


@tla.jit
def publish_gmm2_ready(ready, expert, row, _layout: DispatchLayout):
    """发布 GMM2 slice 的完成计数；调用前须确认输出已写回 GM。"""
    tla.arch.atomic_add(
        ready.ptr + expert * _layout.ready_stride + row // GMM_TILE_M * _layout.ready_words,
        1,
    )
