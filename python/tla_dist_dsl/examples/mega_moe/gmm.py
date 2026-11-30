# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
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

from examples.mega_moe.layouts import DispatchLayout, GmmLayout
from examples.mega_moe.weight_prologue import PrologueEvents


@dataclass(frozen=True)
class CubeEvents:
    a_free0: Any  # MTE1→MTE2：A 槽可复用
    a_free1: Any
    scale_free0: Any  # MTE1→MTE2：scale 槽可复用
    scale_free1: Any
    loaded: Any  # MTE2→MTE1：A/scale 可读
    l0_free0: Any  # CUBE→MTE1：L0 槽可复用
    l0_free1: Any
    l0_loaded: Any  # MTE1→CUBE：L0 数据就绪
    written: Any  # FIX→SCALAR：输出已写回 GM


@tla.jit
def wait_pair(slot, first, second):
    if slot == 0:
        tla.wait_flag(first)
    else:
        tla.wait_flag(second)


@tla.jit
def set_pair(slot, first, second):
    if slot == 0:
        tla.set_flag(first)
    else:
        tla.set_flag(second)


@tla.jit
def make_a8w4_k_plan(actual_m, actual_n, slice_m):
    # kb 由 slice 的 M 决定，ka 由实际 tile 的 M 决定。
    kb = tla.Int32(256)
    if slice_m < 256 and actual_n <= 128:
        kb = tla.Int32(512)
    ka = kb
    aligned_m = (actual_m + 15) // 16 * 16
    if actual_m < actual_n:
        balanced = (actual_n + 2 * aligned_m - 1) // (2 * aligned_m)
        capacity = (128 * 1024) // (aligned_m * kb)
        ka = min(balanced, capacity) * kb
    return ka, kb


@tla.jit
def compute_projection(
    data: tla.Tensor,
    scales: tla.Tensor,
    weight_scales: tla.Tensor,
    output: tla.Tensor,
    l1_ptr: tla.Pointer,
    l0a_ptr: tla.Pointer,
    l0b_ptr: tla.Pointer,
    l0c_ptr: tla.Pointer,
    expert,
    row,
    column,
    actual_m,
    actual_n,
    ka,
    kb,
    bslot,
    aslot,
    sslot,
    l0slot,
    weights_ready: PrologueEvents,
    events: CubeEvents,
    _layout: GmmLayout,
):
    """双缓冲 ka/kb 数据窗口和 K4096 scale，计算一路投影。"""
    c_l0 = tla.make_tensor(
        l0c_ptr,
        tla.make_layout_with_tag((actual_m, actual_n), tla.Float32, tla.arch.L0Clayout),
    )
    zero = actual_m - actual_m
    gm_sa = tla.make_tensor(
        tla.recast_ptr(
            scales.ptr + row.to(tla.Int64) * tla.Int64(_layout.scale_groups),
            dtype=tla.Float8E8M0,
        ),
        tla.make_layout(
            tla.make_shape((1, actual_m), (2, _layout.scale_groups // 2)),
            tla.make_stride((zero, _layout.scale_groups), (1, 2)),
            origin_shape=tla.make_shape(actual_m, _layout.scale_groups),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    gm_sb = tla.make_tensor(
        tla.recast_ptr(
            weight_scales.ptr
            + expert.to(tla.Int64) * tla.Int64(_layout.weight_scale_stride)
            + column.to(tla.Int64) * tla.Int64(_layout.scale_groups),
            dtype=tla.Float8E8M0,
        ),
        tla.make_layout(
            tla.make_shape((2, _layout.scale_groups // 2), (1, actual_n)),
            tla.make_stride((1, 2), (zero, _layout.scale_groups)),
            origin_shape=tla.make_shape(_layout.scale_groups, actual_n),
            layoutTag=tla.arch.ColMajorMxScaleB,
        ),
    )
    for window in tla.range(0, (_layout.k + kb - 1) // kb, 1):
        k = window * kb
        bk = min(kb, _layout.k - k)
        astart = k // ka * ka
        ak = min(ka, _layout.k - astart)
        sstart = k // 4096 * 4096
        sk = min(4096, _layout.k - sstart) // 32
        # L1（KiB）：B=[0,64)/[384,448)，A=[128,256)/[256,384)。
        # A/B scale=[64,96)/[96,128)，第二槽整体偏移 384 KiB。
        ap = tla.recast_ptr(l1_ptr + 128 * 1024 + aslot * (128 * 1024), dtype=tla.Float8E4M3FN)
        sap = tla.recast_ptr(l1_ptr + 64 * 1024 + sslot * (384 * 1024), dtype=tla.Float8E8M0)
        sbp = tla.recast_ptr(l1_ptr + 96 * 1024 + sslot * (384 * 1024), dtype=tla.Float8E8M0)
        a = tla.make_tensor(ap, tla.make_layout_with_tag((actual_m, ak), tla.Float8E4M3FN, tla.arch.zN))
        b = tla.make_tensor(
            tla.recast_ptr(l1_ptr + bslot * (384 * 1024), dtype=tla.Float8E4M3FN),
            tla.make_layout_with_tag((bk, actual_n), tla.Float8E4M3FN, tla.arch.nZ),
        )
        sa = tla.make_tensor(
            sap,
            tla.make_layout_with_tag((actual_m, sk), tla.Float8E8M0, tla.arch.zZMxScale),
        )
        sb = tla.make_tensor(
            sbp,
            tla.make_layout_with_tag((sk, actual_n), tla.Float8E8M0, tla.arch.nNMxScale),
        )
        if k == sstart:
            wait_pair(sslot, events.scale_free0, events.scale_free1)
            tla.copy(
                sa,
                tla.get_tile(gm_sa, tla.make_coord(0, sstart // 32), tla.make_shape(actual_m, sk)),
            )
            tla.copy(
                sb,
                tla.get_tile(gm_sb, tla.make_coord(sstart // 32, 0), tla.make_shape(sk, actual_n)),
            )
        if k == astart:
            wait_pair(aslot, events.a_free0, events.a_free1)
            gm_a = tla.make_tensor(
                tla.recast_ptr(
                    data.ptr + row.to(tla.Int64) * tla.Int64(_layout.k) + astart.to(tla.Int64),
                    dtype=tla.Float8E4M3FN,
                ),
                tla.make_layout(
                    tla.make_shape(actual_m, ak),
                    tla.make_stride(_layout.k, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(a, gm_a)
        if bslot == 0:
            tla.cross_core_wait_flag(weights_ready.ready0, tla.pipes.MTE1, aiv_id=0)
        else:
            tla.cross_core_wait_flag(weights_ready.ready1, tla.pipes.MTE1, aiv_id=0)
        tla.set_flag(events.loaded)
        tla.wait_flag(events.loaded)
        for inner in tla.range(0, (bk + 127) // 128, 1):
            kk = min(128, bk - inner * 128)
            a0 = tla.make_tensor(
                l0a_ptr + l0slot * 32768,
                tla.make_layout_with_tag((actual_m, kk), tla.Float8E4M3FN, tla.arch.zN),
            )
            b0 = tla.make_tensor(
                l0b_ptr + l0slot * 32768,
                tla.make_layout_with_tag((kk, actual_n), tla.Float8E4M3FN, tla.arch.nZ),
            )
            wait_pair(l0slot, events.l0_free0, events.l0_free1)
            tla.copy(
                a0,
                tla.get_tile(
                    a,
                    tla.make_coord(0, k - astart + inner * 128),
                    tla.make_shape(actual_m, kk),
                ),
                scale=tla.get_tile(
                    sa,
                    tla.make_coord(0, (k - sstart + inner * 128) // 32),
                    tla.make_shape(actual_m, kk // 32),
                ),
            )
            tla.copy(
                b0,
                tla.get_tile(b, tla.make_coord(inner * 128, 0), tla.make_shape(kk, actual_n)),
                scale=tla.get_tile(
                    sb,
                    tla.make_coord((k - sstart + inner * 128) // 32, 0),
                    tla.make_shape(kk // 32, actual_n),
                ),
            )
            tla.set_flag(events.l0_loaded)
            tla.wait_flag(events.l0_loaded)
            unit_flag = 3 if k + inner * 128 + kk == _layout.k else 2
            tla.mmad_mx(
                c_l0,
                a0,
                b0,
                init_c=(window == 0 and inner == 0),
                unit_flag=unit_flag,
                compute_order=tla.params.ComputeOrder.N_FIRST,
            )
            set_pair(l0slot, events.l0_free0, events.l0_free1)
            l0slot = 1 - l0slot
        next_k = k + bk
        if next_k == _layout.k or next_k % ka == 0:
            set_pair(aslot, events.a_free0, events.a_free1)
            aslot = 1 - aslot
        if bslot == 0:
            tla.cross_core_set_flag(weights_ready.free0, tla.pipes.MTE1, aiv_id=0)
        else:
            tla.cross_core_set_flag(weights_ready.free1, tla.pipes.MTE1, aiv_id=0)
        bslot = 1 - bslot
        if next_k == _layout.k or next_k % 4096 == 0:
            set_pair(sslot, events.scale_free0, events.scale_free1)
            sslot = 1 - sslot
    dest = output.ptr + row.to(tla.Int64) * tla.Int64(_layout.n) + column.to(tla.Int64)
    dst_tile = tla.make_tensor(
        dest,
        tla.make_layout(
            tla.make_shape(actual_m, actual_n),
            tla.make_stride(_layout.n, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(
        dst_tile,
        c_l0,
        params=tla.params.CopyL0C2DstParams(
            unit_flag=3,
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=64.0,
        ),
    )
    return bslot, aslot, sslot, l0slot


@tla.jit
def begin_cube_slice(events: CubeEvents, weights: PrologueEvents):
    tla.cross_core_set_flag(weights.free0, tla.pipes.MTE1, aiv_id=0)
    tla.cross_core_set_flag(weights.free1, tla.pipes.MTE1, aiv_id=0)
    tla.set_flag(events.a_free0)
    tla.set_flag(events.a_free1)
    tla.set_flag(events.scale_free0)
    tla.set_flag(events.scale_free1)
    tla.set_flag(events.l0_free0)
    tla.set_flag(events.l0_free1)


@tla.jit
def end_cube_slice(events: CubeEvents):
    tla.wait_flag(events.a_free0)
    tla.wait_flag(events.a_free1)
    tla.wait_flag(events.scale_free0)
    tla.wait_flag(events.scale_free1)
    tla.wait_flag(events.l0_free0)
    tla.wait_flag(events.l0_free1)


@tla.jit
def publish_slice(ready, expert, row, _layout: DispatchLayout):
    """发布 GMM2 slice 的完成计数；调用前须确认输出已写回 GM。"""
    tla.arch.atomic_add(
        ready.ptr + expert * _layout.ready_stride + row // 256 * _layout.ready_words,
        1,
    )
