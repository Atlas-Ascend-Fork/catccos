# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Triple-buffered L1 prefetch and double-buffered L0 accumulation for BF16 and MX matmul."""

from __future__ import annotations

from dataclasses import dataclass

from catlass import tla
from catlass import types as tla_types
from common import TilingParams
from common.dgemm.block.block_mmad import MmadBuffers
from common.dgemm.tile.mx_copy import SCALE_GROUP, copy_mx_a_to_l0, copy_mx_b_to_l0


L1_STAGES = 3
L0_SLOTS = 2


@dataclass(frozen=True)
class PipelineFlags:
    l1a_free: tuple
    l1b_free: tuple
    l1a_ready: tuple
    l1b_ready: tuple
    l0a_free: tuple
    l0b_free: tuple
    l0_ready: tla_types.TlaFlag


@tla.jit
def make_mmad_pipeline(a_gm, b_gm, tiling: TilingParams):
    tm, tn, tk = tiling.l1_tm, tiling.l1_tn, tiling.l1_tk
    a_type, b_type = a_gm.ptr.dtype, b_gm.ptr.dtype
    l1a = tla.allocate(L1_STAGES * tm * tk, a_type, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(L1_STAGES * tn * tk, b_type, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(L0_SLOTS * tiling.l0_tm * tiling.l0_tk, a_type, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(L0_SLOTS * tiling.l0_tn * tiling.l0_tk, b_type, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tiling.l0_tm * tiling.l0_tn, tla.Float32, tla.AddressSpace.l0c, 1024)
    l1sa, l1sb = None, None
    if tla.const_expr(tiling.use_mx):
        groups = tk * tiling.scale_factor_k // SCALE_GROUP
        l1sa = tla.allocate(L1_STAGES * tm * groups, tla.Float8E8M0, tla.AddressSpace.l1, 512)
        l1sb = tla.allocate(L1_STAGES * tn * groups, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    buffers = MmadBuffers(l1a, l1b, l0a, l0b, l0c, l1sa, l1sb)
    # 用独立的事件协调 A、B 的预取和缓冲槽复用。
    flags = PipelineFlags(
        tuple(tla.flag(f"l1a_free{i}", tla.pipes.MTE1, tla.pipes.MTE2) for i in tla.range_constexpr(L1_STAGES)),
        tuple(tla.flag(f"l1b_free{i}", tla.pipes.MTE1, tla.pipes.MTE2) for i in tla.range_constexpr(L1_STAGES)),
        tuple(tla.flag(f"l1a_ready{i}", tla.pipes.MTE2, tla.pipes.MTE1) for i in tla.range_constexpr(L1_STAGES)),
        tuple(tla.flag(f"l1b_ready{i}", tla.pipes.MTE2, tla.pipes.MTE1) for i in tla.range_constexpr(L1_STAGES)),
        tuple(tla.flag(f"l0a_free{i}", tla.pipes.CUBE, tla.pipes.MTE1) for i in tla.range_constexpr(L0_SLOTS)),
        tuple(tla.flag(f"l0b_free{i}", tla.pipes.CUBE, tla.pipes.MTE1) for i in tla.range_constexpr(L0_SLOTS)),
        tla.flag("l0_ready", tla.pipes.MTE1, tla.pipes.CUBE),
    )
    return buffers, flags


@tla.jit
def slot_event(slot, flags, emit: tla.Constexpr):
    if slot == 0:
        emit(flags[0])
    else:
        if tla.const_expr(len(flags) == L0_SLOTS):
            emit(flags[1])
        else:
            if slot == 1:
                emit(flags[1])
            else:
                emit(flags[2])


@tla.jit
def accumulate_l1_block(
    acc,
    rows,
    cols,
    width,
    step,
    steps,
    stage,
    scale_stage,
    l0_slot,
    buffers: MmadBuffers,
    flags: PipelineFlags,
    tiling: TilingParams,
):
    """Accumulate one prefetched K block into L0C and return the next L0 slot."""
    tm, tn, tk = tiling.l1_tm, tiling.l1_tn, tiling.l1_tk
    l0_k = tiling.l0_tk
    a_l1 = tla.make_tensor(
        buffers.l1a + stage * (tm * tk), tla.make_layout_with_tag((rows, width), buffers.l1a.dtype, tla.arch.zN)
    )
    b_l1 = tla.make_tensor(
        buffers.l1b + stage * (tn * tk), tla.make_layout_with_tag((width, cols), buffers.l1b.dtype, tla.arch.nZ)
    )
    if tla.const_expr(tiling.use_mx):
        groups = tk * tiling.scale_factor_k // SCALE_GROUP
        sa_l1 = tla.make_tensor(
            buffers.l1sa + scale_stage * (tm * groups),
            tla.make_layout_with_tag((rows, groups), tla.Float8E8M0, tla.arch.zZMxScale),
        )
        sb_l1 = tla.make_tensor(
            buffers.l1sb + scale_stage * (tn * groups),
            tla.make_layout_with_tag((groups, cols), tla.Float8E8M0, tla.arch.nNMxScale),
        )
    else:
        slot_event(stage, flags.l1a_ready, tla.wait_flag)
        slot_event(stage, flags.l1b_ready, tla.wait_flag)

    # 沿 K 维拆分 L1 数据块，交替搬入两组 L0 缓冲区。
    inner_steps = (width + l0_k - 1) // l0_k
    for inner in tla.range(0, inner_steps, 1):
        a_sub = tla.tile_view(a_l1, tla.make_shape(tm, l0_k), tla.make_coord(0, inner))
        b_sub = tla.tile_view(b_l1, tla.make_shape(l0_k, tn), tla.make_coord(inner, 0))
        a_l0 = tla.make_tensor_like(buffers.l0a + l0_slot * (tm * l0_k), a_sub, tla.arch.zN)
        b_l0 = tla.make_tensor_like(buffers.l0b + l0_slot * (tn * l0_k), b_sub, tla.arch.nZ)

        slot_event(l0_slot, flags.l0a_free, tla.wait_flag)
        if tla.const_expr(tiling.use_mx):
            scale_idx = (step % tiling.scale_factor_k) * (tk // l0_k) + inner
            if inner == 0:
                slot_event(stage, flags.l1a_ready, tla.wait_flag)
            copy_mx_a_to_l0(a_l0, a_sub, sa_l1, tm, l0_k, scale_idx)
            if inner + 1 == inner_steps:
                slot_event(stage, flags.l1a_free, tla.set_flag)

            slot_event(l0_slot, flags.l0b_free, tla.wait_flag)
            if inner == 0:
                slot_event(stage, flags.l1b_ready, tla.wait_flag)
            copy_mx_b_to_l0(b_l0, b_sub, sb_l1, tn, l0_k, scale_idx)
            if inner + 1 == inner_steps:
                slot_event(stage, flags.l1b_free, tla.set_flag)
        else:
            slot_event(l0_slot, flags.l0b_free, tla.wait_flag)
            tla.copy(a_l0, a_sub)
            tla.copy(b_l0, b_sub)
            if inner + 1 == inner_steps:
                slot_event(stage, flags.l1a_free, tla.set_flag)
                slot_event(stage, flags.l1b_free, tla.set_flag)

        tla.set_flag(flags.l0_ready)
        tla.wait_flag(flags.l0_ready)

        # 首个子块初始化 L0C，最后一个子块累加完成后才允许写回。
        init_c = step == 0 and inner == 0
        last = step + 1 == steps and inner + 1 == inner_steps
        if tla.const_expr(tiling.use_mx):
            tla.mmad_mx(
                acc,
                a_l0,
                b_l0,
                init_c=init_c,
                unit_flag=3 if last else 2,
                compute_order=tla.params.ComputeOrder.N_FIRST,
            )
        else:
            tla.mmad(
                acc,
                a_l0,
                b_l0,
                init_c=init_c,
                unit_flag=3 if last else 2,
                compute_order=tla.params.ComputeOrder.N_FIRST,
            )

        if tla.const_expr(tiling.use_mx):
            slot_event(l0_slot, flags.l0b_free, tla.set_flag)
            slot_event(l0_slot, flags.l0a_free, tla.set_flag)
        else:
            slot_event(l0_slot, flags.l0a_free, tla.set_flag)
            slot_event(l0_slot, flags.l0b_free, tla.set_flag)
        l0_slot = 1 - l0_slot
    return l0_slot
