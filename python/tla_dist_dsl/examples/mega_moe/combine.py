# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""metadata 整行 PUT，以及按 top-k 槽顺序的 FP32 加权 Unpermute。"""

from catccos import tla_dist

# isort: split
from catlass import tla

from examples.mega_moe.dispatch import RingFlags, set_ring, wait_ring
from examples.mega_moe.layouts import CombineLayout


@tla.jit
def send_rows(output, metadata, expanded, scratch, begin, count, _layout: CombineLayout):
    """RunTokenCombineSlice：1536 条 metadata 分批，BF16 行流水，退出前 Drain。"""
    width = _layout.hidden
    meta = tla.make_tensor(
        tla.recast_ptr(scratch + 200 * 1024, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(1536, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor),
    )
    meta_loaded = tla.flag("combine_meta_loaded", tla.pipes.MTE2, tla.pipes.SCALAR, id=0)
    loaded = RingFlags(
        tla.flag("combine_loaded0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
        tla.flag("combine_loaded1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
        tla.flag("combine_loaded2", tla.pipes.MTE2, tla.pipes.MTE3, id=2),
        tla.flag("combine_loaded3", tla.pipes.MTE2, tla.pipes.MTE3, id=3),
        tla.flag("combine_loaded4", tla.pipes.MTE2, tla.pipes.MTE3, id=4),
        tla.flag("combine_loaded5", tla.pipes.MTE2, tla.pipes.MTE3, id=5),
    )
    free = RingFlags(
        tla.flag("combine_free0", tla.pipes.MTE3, tla.pipes.MTE2, id=0),
        tla.flag("combine_free1", tla.pipes.MTE3, tla.pipes.MTE2, id=1),
        tla.flag("combine_free2", tla.pipes.MTE3, tla.pipes.MTE2, id=2),
        tla.flag("combine_free3", tla.pipes.MTE3, tla.pipes.MTE2, id=3),
        tla.flag("combine_free4", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        tla.flag("combine_free5", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
    )
    buffers = _layout.combine_buffers
    for batch in tla.range(0, count, 1536):
        rows = min(1536, count - batch)
        meta_dst = tla.make_tensor(
            meta.ptr,
            tla.make_layout(
                tla.make_shape(rows, 8),
                tla.make_stride(8, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        meta_src = tla.make_tensor(
            metadata.ptr + (begin + batch).to(tla.Int64) * tla.Int64(8),
            tla.make_layout(
                tla.make_shape(rows, 8),
                tla.make_stride(8, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(meta_dst, meta_src)
        tla.set_flag(meta_loaded)
        tla.wait_flag(meta_loaded)
        for row in tla.range(0, rows, 1):
            slot = row % buffers
            if row >= buffers:
                wait_ring(slot, free)
            ub = tla.make_tensor(
                tla.recast_ptr(scratch + 64 * 1024 + slot * width * 2, dtype=tla.BFloat16),
                tla.make_layout(
                    tla.make_shape(1, width),
                    tla.make_stride(width, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            src = tla.make_tensor(
                output.ptr + (begin + batch + row).to(tla.Int64) * tla.Int64(width),
                tla.make_layout(
                    tla.make_shape(1, width),
                    tla.make_stride(width, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(ub, src)
            set_ring(slot, loaded)
            wait_ring(slot, loaded)
            peer, token, expert_slot = meta[row, 0], meta[row, 1], meta[row, 2]
            dst = tla.make_tensor(
                expanded.ptr
                + (token.to(tla.Int64) * tla.Int64(_layout.topk) + expert_slot.to(tla.Int64)) * tla.Int64(width),
                tla.make_layout(
                    tla.make_shape(1, width),
                    tla.make_stride(width, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla_dist.remote_copy(dst, ub, tla_dist.params.CopyParams(mode="put"), peer=peer)
            set_ring(slot, free)
        for final_slot in tla.range(0, min(rows, buffers), 1):
            wait_ring(final_slot, free)


@tla.jit
def cast_bf16_fp32(dst, src, count: tla.Constexpr[int]):
    """Exact BF16 widening in UB; hidden is a compile-time multiple of 64."""
    source = tla.make_tensor(src, tla.make_layout(tla.make_shape(count), tla.make_stride(1)))
    target = tla.make_tensor(dst, tla.make_layout(tla.make_shape(count), tla.make_stride(1)))
    with tla.vec.func(mode="simd"):
        full_store = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for block in tla.range(0, count // 64, 1):
            value = (
                tla.tile_view(source, tla.make_shape(64), tla.make_coord(block))
                .load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                .to(tla.Float32, tla.params.CastParams())
            )
            tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).store(value, mask=full_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def muls_fp32(dst, src, scalar, count: tla.Constexpr[int]):
    """Store src * scalar without reading the previous destination."""
    layout = tla.make_layout(tla.make_shape(count), tla.make_stride(1))
    source = tla.make_tensor(src, layout)
    target = tla.make_tensor(dst, layout)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for block in tla.range(0, count // 64, 1):
            x = tla.tile_view(source, tla.make_shape(64), tla.make_coord(block)).load()
            tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).store(x * scalar, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def muls_add_fp32(accumulator, src, scalar, count: tla.Constexpr[int]):
    """Accumulate src * scalar with separate FP32 rounding; product stays in a register."""
    layout = tla.make_layout(tla.make_shape(count), tla.make_stride(1))
    source = tla.make_tensor(src, layout)
    target = tla.make_tensor(accumulator, layout)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for block in tla.range(0, count // 64, 1):
            x = tla.tile_view(source, tla.make_shape(64), tla.make_coord(block)).load()
            product = x * scalar
            y = tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).load()
            result = y + product
            tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).store(result, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def cast_fp32_bf16_rint(dst, src, count: tla.Constexpr[int]):
    """Narrow one UB row with the saturating RINT conversion used by Unpermute."""
    layout = tla.make_layout(tla.make_shape(count), tla.make_stride(1))
    source = tla.make_tensor(src, layout)
    target = tla.make_tensor(dst, layout)
    cast = tla.params.CastParams(
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        for block in tla.range(0, count // 64, 1):
            value = tla.tile_view(source, tla.make_shape(64), tla.make_coord(block)).load()
            tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).store(
                value.to(tla.BFloat16, cast), pack, mask=mask
            )


@tla.jit
def unpermute(
    expanded,
    weights,
    output,
    scratch,
    job,
    jobs,
    _layout: CombineLayout,
):
    """逐段对应 C++ UnpermuteTokens / ProcessTokenUnpermuteBatch / AccumulateMoeExpertsForToken。"""
    config = _layout.unpermute
    rows_per_job = (_layout.tokens + jobs - 1) // jobs
    begin = job * rows_per_job
    count = min(rows_per_job, max(0, _layout.tokens - begin))
    input_buffers = tla.Int32(config.full.input_buffers)
    tokens_per_batch = tla.Int32(config.full.tokens_per_batch)
    if job >= config.full_job_count:
        input_buffers = tla.Int32(config.tail.input_buffers)
        tokens_per_batch = tla.Int32(config.tail.tokens_per_batch)
    if count > 0:
        free = RingFlags(
            tla.flag("unpermute_free0", tla.pipes.VECTOR, tla.pipes.MTE2, id=0),
            tla.flag("unpermute_free1", tla.pipes.VECTOR, tla.pipes.MTE2, id=1),
            tla.flag("unpermute_free2", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
            tla.flag("unpermute_free3", tla.pipes.VECTOR, tla.pipes.MTE2, id=3),
            tla.flag("unpermute_free4", tla.pipes.VECTOR, tla.pipes.MTE2, id=4),
            tla.flag("unpermute_free5", tla.pipes.VECTOR, tla.pipes.MTE2, id=5),
        )
        loaded = RingFlags(
            tla.flag("unpermute_loaded0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
            tla.flag("unpermute_loaded1", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
            tla.flag("unpermute_loaded2", tla.pipes.MTE2, tla.pipes.VECTOR, id=2),
            tla.flag("unpermute_loaded3", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
            tla.flag("unpermute_loaded4", tla.pipes.MTE2, tla.pipes.VECTOR, id=4),
            tla.flag("unpermute_loaded5", tla.pipes.MTE2, tla.pipes.VECTOR, id=5),
        )
        scalar_ready = RingFlags(
            tla.flag("unpermute_scalar0", tla.pipes.SCALAR, tla.pipes.VECTOR, id=0),
            tla.flag("unpermute_scalar1", tla.pipes.SCALAR, tla.pipes.VECTOR, id=1),
            tla.flag("unpermute_scalar2", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
            tla.flag("unpermute_scalar3", tla.pipes.SCALAR, tla.pipes.VECTOR, id=3),
            tla.flag("unpermute_scalar4", tla.pipes.SCALAR, tla.pipes.VECTOR, id=4),
            tla.flag("unpermute_scalar5", tla.pipes.SCALAR, tla.pipes.VECTOR, id=5),
        )
        weights_loaded = tla.flag("unpermute_weights_loaded", tla.pipes.MTE2, tla.pipes.SCALAR, id=0)
        computed = tla.flag("unpermute_computed", tla.pipes.VECTOR, tla.pipes.MTE3, id=3)
        written = tla.flag("unpermute_written", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        hidden = _layout.hidden
        topk = _layout.topk
        bf16_slot_bytes = config.full.bf16_slot_bytes
        fp32_slot_bytes = config.full.fp32_slot_bytes
        fp32_base = scratch + (input_buffers + 1) * bf16_slot_bytes
        accumulator = tla.recast_ptr(fp32_base, dtype=tla.Float32)
        weights_base = fp32_base + (input_buffers + 1) * fp32_slot_bytes
        weight_cache = tla.make_tensor(
            tla.recast_ptr(weights_base, dtype=tla.Float32),
            tla.make_layout(tla.make_shape(tokens_per_batch * topk), tla.make_stride(1)),
        )
        result = tla.make_tensor(
            tla.recast_ptr(scratch, dtype=tla.BFloat16),
            tla.make_layout(
                tla.make_shape(1, hidden),
                tla.make_stride(hidden, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.set_flag(written)
        for batch in tla.range(0, count, tokens_per_batch):
            batch_count = min(tokens_per_batch, count - batch)
            weight_count = batch_count * topk
            weight_dest = tla.make_tensor(
                weight_cache.ptr,
                tla.make_layout(
                    tla.make_shape(1, weight_count),
                    tla.make_stride(weight_count, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            weight_source = tla.make_tensor(
                weights.ptr + (begin + batch).to(tla.Int64) * tla.Int64(topk),
                tla.make_layout(
                    tla.make_shape(1, weight_count),
                    tla.make_stride(weight_count, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(weight_dest, weight_source)
            tla.set_flag(weights_loaded)
            tla.wait_flag(weights_loaded)
            for initial_slot in tla.range(0, input_buffers, 1):
                set_ring(initial_slot, free)
            for local_token in tla.range(0, batch_count, 1):
                token = begin + batch + local_token
                for topk_slot in tla.range(0, topk, 1):
                    buffer_slot = (local_token * topk + topk_slot) % input_buffers
                    bf16 = tla.make_tensor(
                        tla.recast_ptr(
                            scratch + (buffer_slot + 1) * bf16_slot_bytes,
                            dtype=tla.BFloat16,
                        ),
                        tla.make_layout(
                            tla.make_shape(1, hidden),
                            tla.make_stride(hidden, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    fp32 = tla.recast_ptr(
                        fp32_base + (buffer_slot + 1) * fp32_slot_bytes,
                        dtype=tla.Float32,
                    )
                    source = tla.make_tensor(
                        expanded.ptr
                        + (token.to(tla.Int64) * tla.Int64(topk) + topk_slot.to(tla.Int64)) * tla.Int64(hidden),
                        tla.make_layout(
                            tla.make_shape(1, hidden),
                            tla.make_stride(hidden, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    wait_ring(buffer_slot, free)
                    tla.copy(bf16, source)
                    set_ring(buffer_slot, loaded)
                    wait_ring(buffer_slot, loaded)
                    cast_bf16_fp32(fp32, bf16.ptr, hidden)
                    set_ring(buffer_slot, scalar_ready)
                    wait_ring(buffer_slot, scalar_ready)
                    topk_weight = weight_cache[local_token * topk + topk_slot]
                    if topk_slot == 0:
                        muls_fp32(accumulator, fp32, topk_weight, hidden)
                    else:
                        muls_add_fp32(accumulator, fp32, topk_weight, hidden)
                    set_ring(buffer_slot, free)
                tla.wait_flag(written)
                cast_fp32_bf16_rint(result.ptr, accumulator, hidden)
                tla.set_flag(computed)
                tla.wait_flag(computed)
                target = tla.make_tensor(
                    output.ptr + token.to(tla.Int64) * tla.Int64(hidden),
                    tla.make_layout(
                        tla.make_shape(1, hidden),
                        tla.make_stride(hidden, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla.copy(target, result)
                tla.set_flag(written)
            for final_slot in tla.range(0, input_buffers, 1):
                wait_ring(final_slot, free)
        tla.wait_flag(written)
