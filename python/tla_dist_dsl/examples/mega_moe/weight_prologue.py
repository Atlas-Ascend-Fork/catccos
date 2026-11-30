# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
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

from examples.mega_moe.layouts import GmmLayout


@dataclass(frozen=True)
class PrologueEvents:
    input0: Any
    input1: Any
    input2: Any
    input3: Any
    output0: Any
    output1: Any
    output2: Any
    output3: Any
    loaded0: Any
    loaded1: Any
    loaded2: Any
    loaded3: Any
    computed0: Any
    computed1: Any
    computed2: Any
    computed3: Any
    free0: Any
    free1: Any
    ready0: Any
    ready1: Any


@tla.jit
def wait_slot(slot, f0, f1, f2, f3) -> None:
    if slot == 0:
        tla.wait_flag(f0)
    elif slot == 1:
        tla.wait_flag(f1)
    elif slot == 2:
        tla.wait_flag(f2)
    else:
        tla.wait_flag(f3)


@tla.jit
def set_slot(slot, f0, f1, f2, f3) -> None:
    if slot == 0:
        tla.set_flag(f0)
    elif slot == 1:
        tla.set_flag(f1)
    elif slot == 2:
        tla.set_flag(f2)
    else:
        tla.set_flag(f3)


@tla.jit
def expand_fp4_half(input_ptr: tla.Pointer, output_ptr: tla.Pointer, elements) -> None:
    """将 E2M1 展开为 FP4/64 的 E4M3 编码，按 256B 向量交错写出。"""
    packed = tla.make_tensor(input_ptr, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
    expanded = tla.make_tensor(
        output_ptr,
        tla.make_layout(tla.make_shape(127 * 1024 + 256), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simd"):
        all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)
        lanes = tla.arange(dtype=tla.Int8)
        parity = tla.bitwise_and(lanes, tla.full(1, tla.Int8)).bitcast(tla.UInt8)
        even = tla.cmp(parity, tla.full(0, tla.Int8).bitcast(tla.UInt8), "eq")
        for vector in tla.range(0, elements // 256, 1):
            src = tla.tile_view(packed, tla.make_shape(128), tla.make_coord(vector))
            # 每字节复制为偶/奇 lane，分别解码 low/high nibble。
            values = src.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_US_B8))
            low = tla.shift_right(tla.shift_left(values, 4), 2)
            high = tla.shift_right(values, 2)
            bits = tla.bitwise_and(tla.where(even, low, high), tla.full(-100, tla.Int8))
            dst = tla.tile_view(expanded, tla.make_shape(256), tla.make_coord(vector * 4))
            dst.store(bits, mask=all_lanes)


@tla.jit
def copy_expanded_half(output_ptr: tla.Pointer, l1_ptr: tla.Pointer, vectors) -> None:
    """将 UB 交错向量收集到连续 L1 NZ 布局。"""
    shape = tla.make_shape((16, 1), (32, vectors))
    origin = tla.make_shape(8, vectors * 32)
    src = tla.make_tensor(
        output_ptr,
        tla.make_layout(
            shape,
            tla.make_stride((32, 512), (1, 1024)),
            origin_shape=origin,
            layoutTag=tla.arch.zN,
        ),
    )
    dst = tla.make_tensor(
        l1_ptr,
        tla.make_layout(
            shape,
            tla.make_stride((32, 512), (1, 256)),
            origin_shape=origin,
            layoutTag=tla.arch.zN,
        ),
    )
    tla.copy(dst, src)


@tla.jit
def produce_weight_projection(
    weights: tla.Tensor,
    ub_ptr: tla.Pointer,
    l1_ptr: tla.Pointer,
    expert,
    column,
    actual_n,
    kb,
    l1_slot,
    ub_slot,
    events: PrologueEvents,
    _layout: GmmLayout,
):
    """向 L1 写入一路投影，返回下一组 L1/UB 槽号。"""
    half_k = kb // 2
    for window in tla.range(0, (_layout.k + kb - 1) // kb, 1):
        actual_k = min(kb, _layout.k - window * kb)
        b_ptr = l1_ptr + l1_slot * (384 * 1024)
        for offset in tla.range(0, actual_k, half_k):
            count = min(half_k, actual_k - offset)
            k_start = window * kb + offset
            in_ptr = ub_ptr + ub_slot * 16384
            out_ptr = ub_ptr + 65536 + ub_slot * 256
            wait_slot(ub_slot, events.input0, events.input1, events.input2, events.input3)
            # Packed NZ：[K/32, N/16, 16, 16 bytes]。
            gm_offset = expert.to(tla.Int64) * tla.Int64(_layout.weight_stride)
            gm_offset += (k_start // 32).to(tla.Int64) * tla.Int64(_layout.n * 16)
            gm_offset += column.to(tla.Int64) * tla.Int64(16)
            source = tla.make_tensor(
                weights.ptr + gm_offset,
                tla.make_layout(
                    tla.make_shape(count // 32, actual_n * 16),
                    tla.make_stride(_layout.n * 16, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            target = tla.make_tensor(
                in_ptr,
                tla.make_layout(
                    tla.make_shape(count // 32, actual_n * 16),
                    tla.make_stride(actual_n * 16, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(target, source)
            set_slot(ub_slot, events.loaded0, events.loaded1, events.loaded2, events.loaded3)
            wait_slot(ub_slot, events.loaded0, events.loaded1, events.loaded2, events.loaded3)
            if offset == 0:
                if l1_slot == 0:
                    tla.cross_core_wait_flag(events.free0, tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(events.free1, tla.pipes.MTE3, aiv_id=0)
            wait_slot(ub_slot, events.output0, events.output1, events.output2, events.output3)
            elements = count * actual_n
            expand_fp4_half(in_ptr, out_ptr, elements)
            set_slot(
                ub_slot,
                events.computed0,
                events.computed1,
                events.computed2,
                events.computed3,
            )
            set_slot(ub_slot, events.input0, events.input1, events.input2, events.input3)
            wait_slot(
                ub_slot,
                events.computed0,
                events.computed1,
                events.computed2,
                events.computed3,
            )
            copy_expanded_half(out_ptr, b_ptr + offset * actual_n, elements // 256)
            set_slot(ub_slot, events.output0, events.output1, events.output2, events.output3)
            ub_slot = (ub_slot + 1) % 4
        # 两个半块均写入 L1 后才发布 ready。
        if l1_slot == 0:
            tla.cross_core_set_flag(events.ready0, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_set_flag(events.ready1, tla.pipes.MTE3, aiv_id=0)
        l1_slot = 1 - l1_slot
    return l1_slot, ub_slot


@tla.jit
def begin_prologue_slice(events: PrologueEvents):
    tla.set_flag(events.input0)
    tla.set_flag(events.input1)
    tla.set_flag(events.input2)
    tla.set_flag(events.input3)
    tla.set_flag(events.output0)
    tla.set_flag(events.output1)
    tla.set_flag(events.output2)
    tla.set_flag(events.output3)


@tla.jit
def end_prologue_slice(events: PrologueEvents):
    tla.wait_flag(events.input0)
    tla.wait_flag(events.input1)
    tla.wait_flag(events.input2)
    tla.wait_flag(events.input3)
    tla.wait_flag(events.output0)
    tla.wait_flag(events.output1)
    tla.wait_flag(events.output2)
    tla.wait_flag(events.output3)
    tla.cross_core_wait_flag(events.free0, tla.pipes.MTE3, aiv_id=0)
    tla.cross_core_wait_flag(events.free1, tla.pipes.MTE3, aiv_id=0)
