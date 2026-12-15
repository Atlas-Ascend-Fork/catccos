# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""按 top-k 槽顺序归并专家输出。"""

from dataclasses import dataclass
from typing import Any

from catlass import tla

from examples.mega_moe import protocol
from examples.mega_moe.layouts import CombineLayout


@dataclass(frozen=True)
class UnpermuteRowsEvents:
    input_free: tuple[Any, ...]
    input_loaded: tuple[Any, ...]
    scalar_ready: tuple[Any, ...]
    weights_loaded: Any
    output_ready: Any
    output_written: Any


@dataclass(frozen=True)
class UnpermuteColsEvents:
    input_free: tuple[Any, Any]
    input_loaded: Any
    output_ready: Any
    weights_loaded: Any
    weights_free: Any


@tla.jit
def cast_bf16_to_fp32(dst: tla.Tensor, src: tla.Tensor, count: tla.Constexpr[int]):
    """Widen contiguous 1D UB tensors from BF16 to FP32 in 64-element blocks."""
    with tla.vec.func(mode="simd"):
        full_store = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for block in tla.range(0, count // 64, 1):
            value = (
                tla.tile_view(src, tla.make_shape(64), tla.make_coord(block))
                .load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                .to(tla.Float32, tla.params.CastParams())
            )
            tla.tile_view(dst, tla.make_shape(64), tla.make_coord(block)).store(value, mask=full_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def muls_fp32(dst: tla.Tensor, src: tla.Tensor, scalar: tla.Float32, count: tla.Constexpr[int]):
    """Initialize a contiguous 1D FP32 accumulator with src * scalar."""
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for block in tla.range(0, count // 64, 1):
            x = tla.tile_view(src, tla.make_shape(64), tla.make_coord(block)).load()
            tla.tile_view(dst, tla.make_shape(64), tla.make_coord(block)).store(x * scalar, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def muls_add_fp32(
    acc: tla.Tensor,
    src: tla.Tensor,
    scalar: tla.Float32,
    count: tla.Constexpr[int],
):
    """Accumulate src * scalar into a contiguous 1D tensor with separate FP32 rounding."""
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for block in tla.range(0, count // 64, 1):
            x = tla.tile_view(src, tla.make_shape(64), tla.make_coord(block)).load()
            product = x * scalar
            y = tla.tile_view(acc, tla.make_shape(64), tla.make_coord(block)).load()
            result = y + product
            tla.tile_view(acc, tla.make_shape(64), tla.make_coord(block)).store(result, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def cast_fp32_to_bf16_rint(dst: tla.Tensor, src: tla.Tensor, count: tla.Constexpr[int]):
    """Narrow contiguous 1D UB tensors to BF16 with saturating RINT conversion."""
    cast = tla.params.CastParams(
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        for block in tla.range(0, count // 64, 1):
            value = tla.tile_view(src, tla.make_shape(64), tla.make_coord(block)).load()
            tla.tile_view(dst, tla.make_shape(64), tla.make_coord(block)).store(
                value.to(tla.BFloat16, cast), pack, mask=mask
            )


@tla.jit
def unpermute_rows(
    expanded: tla.Tensor,
    weights: tla.Tensor,
    output: tla.Tensor,
    scratch: tla.Pointer,
    begin,
    count,
    input_buffers,
    tokens_per_batch,
    events: UnpermuteRowsEvents,
    _layout: CombineLayout,
    shared_output: tla.Tensor | None = None,
):
    bf16_slot_bytes = _layout.unpermute_plan.full.bf16_slot_bytes
    fp32_slot_bytes = _layout.unpermute_plan.full.fp32_slot_bytes
    bf16_base = scratch
    fp32_base = bf16_base + (input_buffers + 1) * bf16_slot_bytes
    weights_base = fp32_base + (input_buffers + 1) * fp32_slot_bytes
    acc_base = fp32_base
    result_base = bf16_base
    acc = tla.make_tensor(
        tla.recast_ptr(acc_base, dtype=tla.Float32),
        tla.make_layout(tla.make_shape(_layout.hidden), tla.make_stride(1)),
    )
    result = tla.make_tensor(
        tla.recast_ptr(result_base, dtype=tla.BFloat16),
        tla.make_layout(tla.make_shape(_layout.hidden), tla.make_stride(1)),
    )
    tla.set_flag(events.output_written)
    for batch_offset in tla.range(0, count, tokens_per_batch):
        batch_begin = begin + batch_offset
        batch_count = min(tokens_per_batch, count - batch_offset)
        weight_count = batch_count * _layout.topk
        weight_layout = tla.make_layout(tla.make_shape(weight_count), tla.make_stride(1))
        weight_cache = tla.make_tensor(
            tla.recast_ptr(weights_base, dtype=tla.Float32),
            weight_layout,
        )
        weight_source = tla.make_tensor(
            weights.ptr + batch_begin.to(tla.Int64) * tla.Int64(_layout.topk),
            weight_layout,
        )
        tla.copy(weight_cache, weight_source)
        tla.set_flag(events.weights_loaded)
        tla.wait_flag(events.weights_loaded)
        for initial_slot in tla.range(0, input_buffers, 1):
            protocol.set_event(initial_slot, events.input_free)
        for local_token in tla.range(0, batch_count, 1):
            token = batch_begin + local_token
            items = _layout.topk + _layout.num_shared_experts
            for topk_slot in tla.range(0, items, 1):
                buffer_slot = (local_token * items + topk_slot) % input_buffers
                bf16_slot = tla.make_tensor(
                    tla.recast_ptr(
                        bf16_base + (buffer_slot + 1) * bf16_slot_bytes,
                        dtype=tla.BFloat16,
                    ),
                    tla.make_layout(tla.make_shape(_layout.hidden), tla.make_stride(1)),
                )
                fp32_slot = tla.make_tensor(
                    tla.recast_ptr(
                        fp32_base + (buffer_slot + 1) * fp32_slot_bytes,
                        dtype=tla.Float32,
                    ),
                    tla.make_layout(tla.make_shape(_layout.hidden), tla.make_stride(1)),
                )
                source_ptr = expanded.ptr + (
                    token.to(tla.Int64) * tla.Int64(_layout.topk) + topk_slot.to(tla.Int64)
                ) * tla.Int64(_layout.hidden)
                if tla.const_expr(_layout.num_shared_experts > 0):
                    if topk_slot >= _layout.topk:
                        shared_row = (topk_slot - _layout.topk) * _layout.tokens + token
                        source_ptr = shared_output.ptr + shared_row.to(tla.Int64) * tla.Int64(_layout.hidden)
                source = tla.make_tensor(
                    source_ptr,
                    tla.make_layout(tla.make_shape(_layout.hidden), tla.make_stride(1)),
                )
                protocol.wait_event(buffer_slot, events.input_free)
                tla.copy(bf16_slot, source, cache_policy=tla.params.CachePolicy.DISABLE)
                protocol.set_event(buffer_slot, events.input_loaded)
                protocol.wait_event(buffer_slot, events.input_loaded)
                cast_bf16_to_fp32(fp32_slot, bf16_slot, _layout.hidden)
                protocol.set_event(buffer_slot, events.scalar_ready)
                protocol.wait_event(buffer_slot, events.scalar_ready)
                if tla.const_expr(_layout.num_shared_experts > 0):
                    topk_weight = tla.Float32(1.0)
                    if topk_slot < _layout.topk:
                        topk_weight = weight_cache[local_token * _layout.topk + topk_slot]
                else:
                    topk_weight = weight_cache[local_token * _layout.topk + topk_slot]
                if topk_slot == 0:
                    muls_fp32(acc, fp32_slot, topk_weight, _layout.hidden)
                else:
                    muls_add_fp32(acc, fp32_slot, topk_weight, _layout.hidden)
                protocol.set_event(buffer_slot, events.input_free)
            tla.wait_flag(events.output_written)
            cast_fp32_to_bf16_rint(result, acc, _layout.hidden)
            tla.set_flag(events.output_ready)
            tla.wait_flag(events.output_ready)
            target = tla.make_tensor(
                output.ptr + token.to(tla.Int64) * tla.Int64(_layout.hidden),
                tla.make_layout(tla.make_shape(_layout.hidden), tla.make_stride(1)),
            )
            tla.copy(target, result)
            tla.set_flag(events.output_written)
        for final_slot in tla.range(0, input_buffers, 1):
            protocol.wait_event(final_slot, events.input_free)
    tla.wait_flag(events.output_written)


@tla.jit
def combine_expert_rows(
    expert_tile: tla.Tensor,
    weights: tla.Tensor,
    columns,
    topk: tla.Constexpr[int],
    shared_count: tla.Constexpr[int] = 0,
):
    """融合路径保证列数是 128 的倍数。每轮归并 128 列，最后只舍入一次。"""
    broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
    narrow = tla.params.CastParams(sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        zero = tla.full(0.0, tla.BFloat16)
        vector_layout = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
        for channel in tla.range(0, columns, 128):
            first = tla.make_tensor(expert_tile.ptr + channel, vector_layout)
            scale = tla.tile_view(weights, tla.make_shape(1), tla.make_coord(0)).load(broadcast)
            lo, hi = tla.interleave(zero, first.load())
            total_lo = lo.bitcast(tla.Float32) * scale
            total_hi = hi.bitcast(tla.Float32) * scale
            for topk_slot in tla.range(1, topk, 1):
                value = tla.make_tensor(expert_tile.ptr + topk_slot * columns + channel, vector_layout).load()
                scale = tla.tile_view(weights, tla.make_shape(1), tla.make_coord(topk_slot)).load(broadcast)
                lo, hi = tla.interleave(zero, value)
                total_lo = total_lo + lo.bitcast(tla.Float32) * scale
                total_hi = total_hi + hi.bitcast(tla.Float32) * scale
            if tla.const_expr(shared_count > 0):
                for idx in tla.range_constexpr(shared_count):
                    unweighted = tla.make_tensor(
                        expert_tile.ptr + (topk + idx) * columns + channel, vector_layout
                    ).load()
                    shared_lo, shared_hi = tla.interleave(zero, unweighted)
                    total_lo = total_lo + shared_lo.bitcast(tla.Float32)
                    total_hi = total_hi + shared_hi.bitcast(tla.Float32)
            packed, _ = tla.deinterleave(total_lo.to(tla.BFloat16, narrow), total_hi.to(tla.BFloat16, narrow))
            first.store(packed, mask=mask)


@tla.jit
def unpermute_cols(
    expanded: tla.Tensor,
    weights: tla.Tensor,
    output: tla.Tensor,
    scratch: tla.Pointer,
    begin,
    count,
    weights_offset,
    tokens_per_batch,
    chunk_columns,
    events: UnpermuteColsEvents,
    _layout: CombineLayout,
    shared_output: tla.Tensor | None = None,
):
    """沿 hidden 维按列分块，在每个块内合并同一 token 的各专家输出。"""
    items = _layout.topk + _layout.num_shared_experts
    bf16_slot_bytes = items * chunk_columns * 2
    bf16_base = scratch
    weights_base = bf16_base + weights_offset
    tla.set_flag(events.input_free[0])
    tla.set_flag(events.input_free[1])
    buffer_slot = tla.Int32(0)
    for batch_offset in tla.range(0, count, tokens_per_batch):
        batch_begin = begin + batch_offset
        batch_count = min(tokens_per_batch, count - batch_offset)
        weight_count = batch_count * _layout.topk
        weight_layout = tla.make_layout(tla.make_shape(weight_count), tla.make_stride(1))
        weight_cache = tla.make_tensor(
            tla.recast_ptr(weights_base, dtype=tla.Float32),
            weight_layout,
        )
        weight_source = tla.make_tensor(
            weights.ptr + batch_begin.to(tla.Int64) * tla.Int64(_layout.topk),
            weight_layout,
        )
        tla.copy(weight_cache, weight_source)
        tla.set_flag(events.weights_loaded)
        tla.wait_flag(events.weights_loaded)
        for local_token in tla.range(0, batch_count, 1):
            token = (batch_begin + local_token).to(tla.Int64)
            token_weights = tla.tile_view(
                weight_cache,
                tla.make_shape(_layout.topk),
                tla.make_coord(local_token),
            )
            for channel in tla.range(0, _layout.hidden, chunk_columns):
                columns = min(chunk_columns, _layout.hidden - channel)
                bf16_slot_ptr = tla.recast_ptr(bf16_base + buffer_slot * bf16_slot_bytes, dtype=tla.BFloat16)
                bf16_slot = tla.make_tensor(
                    bf16_slot_ptr,
                    tla.make_layout(
                        tla.make_shape(_layout.topk, columns),
                        tla.make_stride(columns, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                source = tla.make_tensor(
                    expanded.ptr + token * tla.Int64(_layout.topk * _layout.hidden) + channel.to(tla.Int64),
                    tla.make_layout(
                        tla.make_shape(_layout.topk, columns),
                        tla.make_stride(_layout.hidden, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                protocol.wait_event(buffer_slot, events.input_free)
                tla.copy(bf16_slot, source, cache_policy=tla.params.CachePolicy.DISABLE)
                if tla.const_expr(_layout.num_shared_experts > 0):
                    shared_slot = tla.make_tensor(
                        bf16_slot_ptr + _layout.topk * columns,
                        tla.make_layout(
                            tla.make_shape(_layout.num_shared_experts, columns),
                            tla.make_stride(columns, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    shared_source = tla.make_tensor(
                        shared_output.ptr + token * tla.Int64(_layout.hidden) + channel.to(tla.Int64),
                        tla.make_layout(
                            tla.make_shape(_layout.num_shared_experts, columns),
                            tla.make_stride(_layout.tokens * _layout.hidden, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    tla.copy(shared_slot, shared_source)
                tla.set_flag(events.input_loaded)
                tla.wait_flag(events.input_loaded)
                expert_tile = tla.make_tensor(
                    bf16_slot_ptr,
                    tla.make_layout(tla.make_shape(items * columns), tla.make_stride(1)),
                )
                combine_expert_rows(expert_tile, token_weights, columns, _layout.topk, _layout.num_shared_experts)
                tla.set_flag(events.output_ready)
                tla.wait_flag(events.output_ready)
                result_layout = tla.make_layout(tla.make_shape(columns), tla.make_stride(1))
                target = tla.make_tensor(
                    output.ptr + token * tla.Int64(_layout.hidden) + channel.to(tla.Int64),
                    result_layout,
                )
                result = tla.make_tensor(bf16_slot_ptr, result_layout)
                tla.copy(target, result)
                protocol.set_event(buffer_slot, events.input_free)
                buffer_slot = 1 - buffer_slot
        tla.set_flag(events.weights_free)
        tla.wait_flag(events.weights_free)
    tla.wait_flag(events.input_free[0])
    tla.wait_flag(events.input_free[1])


@tla.jit
def unpermute(
    expanded: tla.Tensor,
    weights: tla.Tensor,
    output: tla.Tensor,
    scratch: tla.Pointer,
    job,
    jobs,
    events: UnpermuteRowsEvents | UnpermuteColsEvents,
    _layout: CombineLayout,
    shared_output: tla.Tensor | None = None,
):
    """优先在寄存器内归并对齐的 top-k 行。"""
    config = _layout.unpermute_plan
    rows_per_job = (_layout.tokens + jobs - 1) // jobs
    begin = job * rows_per_job
    count = min(rows_per_job, max(0, _layout.tokens - begin))
    if count > 0:
        if tla.const_expr(_layout.use_col_tiles):
            weights_offset, tokens_per_batch, chunk_columns = tla.Int32(0), tla.Int32(0), tla.Int32(0)
            if job >= config.full_job_count:
                weights_offset = tla.Int32(config.tail.weights_offset)
                tokens_per_batch = tla.Int32(config.tail.tokens_per_batch)
                chunk_columns = tla.Int32(config.tail.chunk_columns)
            else:
                weights_offset = tla.Int32(config.full.weights_offset)
                tokens_per_batch = tla.Int32(config.full.tokens_per_batch)
                chunk_columns = tla.Int32(config.full.chunk_columns)
            unpermute_cols(
                expanded,
                weights,
                output,
                scratch,
                begin,
                count,
                weights_offset,
                tokens_per_batch,
                chunk_columns,
                events,
                _layout,
                shared_output,
            )
        else:
            input_buffers, tokens_per_batch = tla.Int32(0), tla.Int32(0)
            if job >= config.full_job_count:
                input_buffers = tla.Int32(config.tail.input_buffers)
                tokens_per_batch = tla.Int32(config.tail.tokens_per_batch)
            else:
                input_buffers = tla.Int32(config.full.input_buffers)
                tokens_per_batch = tla.Int32(config.full.tokens_per_batch)
            unpermute_rows(
                expanded,
                weights,
                output,
                scratch,
                begin,
                count,
                input_buffers,
                tokens_per_batch,
                events,
                _layout,
                shared_output,
            )
