# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""UB 内 SwiGLU、MX 量化与整 tile 流水；默认只写 C++ 需要的 FP8/scale。"""

from dataclasses import dataclass
from typing import Any

import catccos  # noqa: F401

# isort: split
from catlass import tla

from examples.mega_moe.layouts import FusedLayout


@dataclass(frozen=True)
class ActivationEvents:
    gm_written: Any
    input_free: Any
    loaded: Any
    computed: Any
    reusable: Any


@tla.jit
def begin_activation(events: ActivationEvents):
    tla.set_flag(events.input_free)


@tla.jit
def end_activation(events: ActivationEvents):
    tla.wait_flag(events.input_free)


@tla.jit
def mx_group_max_exp(src: tla.Tensor, dst: tla.Tensor, elements: tla.Int32):
    """Write the maximum BF16 exponent bits for each group of 32 tile elements."""
    split = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16)
    store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
    with tla.vec.func(mode="simd"):
        # The post-update store accepts BF16 and preserves the exponent bits.
        dst_window = tla.make_tensor(
            tla.recast_ptr(dst.ptr, dtype=tla.BFloat16),
            tla.make_layout(tla.make_shape(8), tla.make_stride(1)),
        )
        exponent_mask = tla.full(0x7F80, tla.Int16).bitcast(tla.UInt16)
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        for block in tla.range(0, (elements + 255) // 256, 1):
            coord = tla.make_coord(block)
            even, odd = tla.tile_view(src, tla.make_shape(256), coord).load(split)
            even_exp = tla.bitwise_and(even.bitcast(tla.UInt16), exponent_mask)
            odd_exp = tla.bitwise_and(odd.bitcast(tla.UInt16), exponent_mask)
            maximum = tla.max(even_exp, odd_exp).reduce(tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
            dst_window = dst_window.store(maximum.bitcast(tla.BFloat16), store)


@tla.jit
def mx_quantize_to_fp8(src: tla.Tensor, reciprocal: tla.Tensor, dst: tla.Tensor, elements: tla.Int32):
    """Scale in BF16, then round and pack the E4M3FN bytes."""
    split = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16)
    broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_E2B_B16)
    even_cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    odd_cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ONE,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    with tla.vec.func(mode="simd"):
        full_store = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)
        for block in tla.range(0, (elements + 255) // 256, 1):
            coord = tla.make_coord(block)
            even, odd = tla.tile_view(src, tla.make_shape(256), coord).load(split)
            scale = tla.tile_view(reciprocal, tla.make_shape(8), coord).load(broadcast).bitcast(tla.BFloat16)
            even_fp8 = (even * scale).to(tla.Float8E4M3FN, even_cast)
            odd_fp8 = (odd * scale).to(tla.Float8E4M3FN, odd_cast)
            # The casts lower to FP32 widening and fill disjoint byte slots.
            packed = tla.bitwise_or(even_fp8.bitcast(tla.UInt8), odd_fp8.bitcast(tla.UInt8))
            # The caller reserves the entire rounded-up 256-element block.
            tla.tile_view(dst, tla.make_shape(256), coord).store(packed, mask=full_store)


@tla.jit
def quantize_ub(
    activated: tla.Tensor,
    quantized: tla.Tensor,
    scale16: tla.Tensor,
    max_exp: tla.Tensor,
    reciprocal: tla.Tensor,
    elements: tla.Int32,
):
    """MX groups of 32 elements; scratch includes padding to 256 elements.

    scale16 aliases the compact E8M0 byte storage as UInt16.
    """
    mx_group_max_exp(activated, max_exp, elements)
    with tla.vec.func(mode="simd"):
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        exponent_mask = tla.full(0x7F80, tla.Int16).bitcast(tla.UInt16)
        for scale_block in tla.range(0, (elements // 32 + 127) // 128, 1):
            mask, _remaining = tla.update_mask(elements // 32 - scale_block * 128, tla.UInt16)
            exponent = tla.tile_view(max_exp, tla.make_shape(128), tla.make_coord(scale_block)).load()
            zero = tla.cmp(exponent, tla.full(0, tla.Int16).bitcast(tla.UInt16), "eq")
            special = tla.cmp(exponent, exponent_mask, "eq")
            shared = tla.max(exponent, tla.full(0x400, tla.Int16).bitcast(tla.UInt16)) - tla.full(
                0x400, tla.Int16
            ).bitcast(tla.UInt16)
            encoded = tla.shift_right(shared.bitcast(tla.Int16), 7).bitcast(tla.UInt16)
            encoded = tla.where(special, tla.full(255, tla.Int16).bitcast(tla.UInt16), encoded)
            encoded = tla.where(zero, tla.full(0, tla.Int16).bitcast(tla.UInt16), encoded)
            inverse = tla.full(0x7F00, tla.Int16).bitcast(tla.UInt16) - shared
            inverse = tla.where(
                tla.cmp(shared, tla.full(0x7F00, tla.Int16).bitcast(tla.UInt16), "eq"),
                tla.full(0x40, tla.Int16).bitcast(tla.UInt16),
                inverse,
            )
            inverse = tla.where(special, tla.full(0x7F81, tla.Int16).bitcast(tla.UInt16), inverse)
            inverse = tla.where(zero, tla.full(0, tla.Int16).bitcast(tla.UInt16), inverse)
            tla.tile_view(reciprocal, tla.make_shape(128), tla.make_coord(scale_block)).store(inverse, mask=mask)
            tla.tile_view(scale16, tla.make_shape(64), tla.make_coord(scale_block)).store(
                encoded,
                tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B16),
                mask=mask,
            )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    mx_quantize_to_fp8(activated, reciprocal, quantized, elements)


@tla.jit
def swiglu_ub(
    gate: tla.Tensor,
    up: tla.Tensor,
    activated: tla.Tensor,
    elements: tla.Int32,
    clamp: tla.Constexpr[float],
):
    """Apply SwiGLU to flat BF16 views.

    ``elements`` must be a multiple of 64. The output may alias the gate input.
    """
    unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
    widen = tla.params.CastParams(round_mode=tla.params.RoundMode.CAST_NONE)
    narrow = tla.params.CastParams(sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT)
    vector_shape = tla.make_shape(64)
    with tla.vec.func(mode="simd"):
        full_store = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        for block in tla.range(0, elements // 64, 1):
            coord = tla.make_coord(block)
            g = tla.tile_view(gate, vector_shape, coord).load(unpack).to(tla.Float32, widen)
            u = tla.tile_view(up, vector_shape, coord).load(unpack).to(tla.Float32, widen)
            g = tla.min(g, tla.Float32(clamp))
            u = tla.max(tla.min(u, tla.Float32(clamp)), tla.Float32(-clamp))
            denominator = tla.exp(g * tla.Float32(-1.0)) + tla.Float32(1.0)
            result = (g / denominator) * u
            tla.tile_view(activated, vector_shape, coord).store(result.to(tla.BFloat16, narrow), pack, mask=full_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def activate_tile(
    gate_up: tla.Tensor,
    activation: tla.Tensor | None,
    data: tla.Tensor,
    scales: tla.Tensor,
    scratch: tla.Pointer,
    row,
    column,
    rows,
    columns,
    events: ActivationEvents,
    _layout: FusedLayout,
    shared: tla.Constexpr[bool] = False,
):
    """Apply SwiGLU and MX quantization to one GMM1 tile.

    The caller waits on ``input_free`` before calling and sets it after return.
    The final MTE3-to-VECTOR wait orders that release after GM writeback.
    """
    # Pack column tails during the GM-to-UB copy.
    compact_layout = tla.make_layout(
        tla.make_shape(rows, columns),
        tla.make_stride(columns, 1),
        layoutTag=tla.arch.RowMajor,
    )
    gate = tla.make_tensor(tla.recast_ptr(scratch, dtype=tla.BFloat16), compact_layout)
    up = tla.make_tensor(
        tla.recast_ptr(scratch + _layout.activation.up_offset, dtype=tla.BFloat16),
        compact_layout,
    )
    activated = gate
    quantized = tla.make_tensor(
        tla.recast_ptr(scratch + _layout.activation.quant_offset, dtype=tla.UInt8),
        compact_layout,
    )
    if tla.const_expr(shared):
        gate_column = column
        up_column = column + _layout.intermediate
    else:
        gate_column = 2 * column
        up_column = gate_column + _layout.gmm1_tile_n
    tla.copy(
        gate,
        tla.get_tile(gate_up, tla.make_coord(row, gate_column), tla.make_shape(rows, columns)),
    )
    tla.copy(
        up,
        tla.get_tile(
            gate_up,
            tla.make_coord(row, up_column),
            tla.make_shape(rows, columns),
        ),
    )
    tla.set_flag(events.loaded)
    tla.wait_flag(events.loaded)

    payload_layout = tla.make_layout(tla.make_shape(_layout.activation.tile_elements), tla.make_stride(1))
    flat_gate = tla.make_tensor(gate.ptr, payload_layout)
    flat_up = tla.make_tensor(up.ptr, payload_layout)
    flat_activated = flat_gate
    elements = rows * columns
    swiglu_ub(flat_gate, flat_up, flat_activated, elements, _layout.clamp_limit)

    flat_quantized = tla.make_tensor(quantized.ptr, payload_layout)
    scale16 = tla.make_tensor(
        tla.recast_ptr(scratch + _layout.activation.scale_offset, dtype=tla.UInt16),
        tla.make_layout(tla.make_shape(_layout.activation.scale_groups // 2), tla.make_stride(1)),
    )
    groups_layout = tla.make_layout(tla.make_shape(_layout.activation.scale_groups), tla.make_stride(1))
    maximum = tla.make_tensor(
        tla.recast_ptr(scratch + _layout.activation.max_exp_offset, dtype=tla.UInt16),
        groups_layout,
    )
    inverse = tla.make_tensor(
        tla.recast_ptr(scratch + _layout.activation.reciprocal_offset, dtype=tla.UInt16),
        groups_layout,
    )
    quantize_ub(
        flat_activated,
        flat_quantized,
        scale16,
        maximum,
        inverse,
        elements,
    )
    tla.set_flag(events.computed)
    tla.wait_flag(events.computed)
    tla.copy(
        tla.get_tile(data, tla.make_coord(row, column), tla.make_shape(rows, columns)),
        quantized,
    )
    scale_tile = tla.get_tile(scales, tla.make_coord(row, column // 32), tla.make_shape(rows, columns // 32))
    scale_columns = scale_tile.origin_shape[1]
    scale8 = tla.make_tensor(
        tla.recast_ptr(scale16.ptr, dtype=tla.UInt8),
        tla.make_layout(
            tla.make_shape(scale_tile.origin_shape[0], scale_columns),
            tla.make_stride(scale_columns, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(
        scale_tile,
        scale8,
        tla.params.CopyUbToGmParams(compact=True),
    )
    if tla.const_expr(_layout.debug_intermediates and not shared):
        # 仅验证入口启用：写出 BF16 边界，不读回、不参与 GMM2 生产链。
        tla.copy(
            tla.get_tile(activation, tla.make_coord(row, column), tla.make_shape(rows, columns)),
            activated,
        )
    tla.set_flag(events.reusable)
    tla.wait_flag(events.reusable)


@tla.jit
def publish_activation_ready(
    quant_ready: tla.Tensor,
    activation_ready: tla.Tensor,
    index,
    _layout: FusedLayout,
):
    tla.arch.atomic_add(quant_ready.ptr + index, 1)
    if tla.const_expr(_layout.debug_intermediates):
        tla.arch.atomic_add(activation_ready.ptr + index, 1)
