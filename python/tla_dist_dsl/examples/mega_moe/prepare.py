# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""工作区准备、FP8 Pack、C++ SendMask 分批路由和 Count/Prefix，所有任务与同步由 DSL 编排。"""

from dataclasses import dataclass
from typing import Any

from catlass import tla

from catccos import tla_dist
from examples.mega_moe import protocol
from examples.mega_moe.constants import (
    COUNT_STATUS_BYTES,
    ROUTE_COUNT_BITS,
    ROUTE_COUNT_MASK,
    ROUTE_EPOCH_MASK,
)
from examples.mega_moe.layouts import DispatchLayout, FusedLayout, InputLayout, PackLayout


@dataclass(frozen=True)
class ResetEvents:
    zeros_prepared: Any
    reset_done: Any


@tla.jit
def zero_ub(ptr: tla.Pointer, elements):
    target = tla.make_tensor(
        tla.recast_ptr(ptr, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(elements), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simd"):
        for block in tla.range(0, (elements + 63) // 64, 1):
            active, _ = tla.update_mask(elements - block * 64, tla.Int32)
            tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).store(tla.full(0, tla.Int32), mask=active)


@tla.jit
def initialize_input_scratch(scratch: tla.Pointer, _plan: InputLayout, ready):
    # reset 单独清零，mxTemp/xOut0/1/xIn0/1 连续清零。
    zero_ub(scratch + _plan.reset_offset, tla.Int32(_plan.reset_bytes // 4))
    zero_ub(scratch + _plan.mx_offset, tla.Int32((_plan.ring_offset - _plan.mx_offset) // 4))
    tla.set_flag(ready)
    tla.wait_flag(ready)


@tla.jit
def reset_region(
    target: tla.Tensor,
    zeros: tla.Tensor,
    rows: tla.Constexpr[int],
    columns: tla.Constexpr[int],
    job,
    jobs,
):
    if tla.const_expr(columns > 0 and rows > 0):
        total = rows * columns
        per_job = (total + jobs - 1) // jobs
        begin = job * per_job
        count = min(per_job, max(0, total - begin))
        elements_per_copy = zeros.origin_shape[0]
        position = tla.Int32(0)
        while position < count:
            index = begin + position
            row, column = index // columns, index % columns
            take = min(elements_per_copy, min(count - position, columns - column))
            copy_shape = tla.make_shape(take)
            src = tla.tile_view(zeros, copy_shape, tla.make_coord(0))
            dst = tla.make_tensor(
                target.ptr + row * target.origin_shape[1] + column,
                tla.make_layout(copy_shape, tla.make_stride(1), layoutTag=tla.arch.RowMajor),
            )
            tla.copy(dst, src)
            position += take


@tla.jit
def reset_ready_counters(
    count_ready: tla.Tensor,
    dispatch_ready: tla.Tensor,
    gmm1_ready: tla.Tensor,
    activation_ready: tla.Tensor,
    quant_ready: tla.Tensor,
    gmm2_ready: tla.Tensor,
    scratch: tla.Pointer,
    job,
    jobs,
    events: ResetEvents,
    _layout: FusedLayout,
    _plan: InputLayout,
):
    tla.set_flag(events.zeros_prepared)
    tla.wait_flag(events.zeros_prepared)
    zeros_ub = tla.make_tensor(
        tla.recast_ptr(scratch + _plan.reset_offset, dtype=tla.Int32),
        tla.make_layout(
            tla.make_shape(_plan.reset_elements),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    reset_region(
        count_ready,
        zeros_ub,
        _layout.aiv_jobs // 2,
        _layout.dispatch.ready_words,
        job,
        jobs,
    )
    reset_region(
        gmm1_ready,
        zeros_ub,
        _layout.aiv_jobs // 2,
        _layout.dispatch.ready_words,
        job,
        jobs,
    )
    reset_region(
        dispatch_ready,
        zeros_ub,
        _layout.dispatch.experts_per_rank,
        _layout.dispatch.ready_tiles * _layout.dispatch.ready_words,
        job,
        jobs,
    )
    reset_region(
        quant_ready,
        zeros_ub,
        _layout.dispatch.experts_per_rank,
        _layout.dispatch.ready_tiles * _layout.dispatch.ready_words,
        job,
        jobs,
    )
    reset_region(
        gmm2_ready,
        zeros_ub,
        _layout.dispatch.experts_per_rank,
        _layout.dispatch.ready_tiles * _layout.dispatch.ready_words,
        job,
        jobs,
    )
    if tla.const_expr(_layout.debug_intermediates):
        reset_region(
            activation_ready,
            zeros_ub,
            _layout.dispatch.experts_per_rank,
            _layout.dispatch.ready_tiles * _layout.dispatch.ready_words,
            job,
            jobs,
        )
    tla.set_flag(events.reset_done)
    tla.wait_flag(events.reset_done)


@tla.jit
def reset_expanded_rows(
    expanded: tla.Tensor,
    scratch: tla.Pointer,
    job,
    jobs,
    events: ResetEvents,
    _layout: FusedLayout,
    _plan: InputLayout,
):
    if tla.const_expr(
        _layout.max_output < _layout.world * _layout.tokens * min(_layout.topk, _layout.experts_per_rank)
    ):
        # 可能发生裁剪时预先清零接收区，未回写的槽以零参与归并。
        tla.set_flag(events.zeros_prepared)
        tla.wait_flag(events.zeros_prepared)
        zeros = tla.make_tensor(
            tla.recast_ptr(scratch + _plan.reset_offset, dtype=tla.BFloat16),
            tla.make_layout(
                tla.make_shape(2 * _plan.reset_elements),
                tla.make_stride(1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        reset_region(expanded, zeros, _layout.tokens * _layout.topk, _layout.hidden, job, jobs)
        tla.set_flag(events.reset_done)
        tla.wait_flag(events.reset_done)


@dataclass(frozen=True)
class PackEvents:
    ub_free: tuple[Any, Any]
    ub_loaded: tuple[Any, Any]


@tla.jit
def pack_tokens(
    data: tla.Tensor,
    scale: tla.Tensor,
    packed: tla.Tensor,
    scratch: tla.Pointer,
    job,
    jobs,
    events: PackEvents,
    _layout: PackLayout,
):
    tokens = data.origin_shape[0]
    per_job = (tokens + jobs - 1) // jobs
    begin = job * per_job
    count = min(per_job, max(0, tokens - begin))
    for flag_slot in tla.range_constexpr(2):
        tla.set_flag(events.ub_free[flag_slot])
    for index in tla.range(0, count, 1):
        slot = index % 2
        protocol.wait_event(slot, events.ub_free)
        data_ptr = tla.recast_ptr(scratch + slot * _layout.record_bytes, dtype=tla.UInt8)
        data_ub = tla.make_tensor(
            data_ptr,
            tla.make_layout(
                tla.make_shape(1, _layout.hidden),
                tla.make_stride(_layout.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        scale_ub = tla.make_tensor(
            data_ptr + _layout.data_bytes,
            tla.make_layout(
                tla.make_shape(1, _layout.scale_bytes),
                tla.make_stride(_layout.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        record_ub = tla.make_tensor(
            data_ptr,
            tla.make_layout(
                tla.make_shape(1, _layout.record_bytes),
                tla.make_stride(_layout.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        token = begin + index
        tla.copy(
            data_ub,
            tla.get_tile(data, tla.make_coord(token, 0), tla.make_shape(1, _layout.hidden)),
        )
        tla.copy(
            scale_ub,
            tla.get_tile(
                scale,
                tla.make_coord(token, 0),
                tla.make_shape(1, _layout.scale_bytes),
            ),
        )
        protocol.set_event(slot, events.ub_loaded)
        protocol.wait_event(slot, events.ub_loaded)
        tla.copy(
            tla.get_tile(
                packed,
                tla.make_coord(token, 0),
                tla.make_shape(1, _layout.record_bytes),
            ),
            record_ub,
        )
        protocol.set_event(slot, events.ub_free)
    for flag_slot in tla.range_constexpr(2):
        tla.wait_flag(events.ub_free[flag_slot])


@tla.jit
def create_route_indices(indices: tla.Tensor, start, valid):
    """Fill the valid prefix of the UB tensor with consecutive Int32 indices."""
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(start, dtype=tla.Int32)
        remaining = valid
        for block in tla.range(0, (valid + 63) // 64, 1):
            mask, remaining = tla.update_mask(remaining, tla.Int32)
            tile = tla.tile_view(indices, tla.make_shape(64), tla.make_coord(block))
            tile.store(lanes, mask=mask)
            lanes = lanes + tla.Int32(64)


@tla.jit
def gather_mask(
    matched_indices: tla.Tensor,
    indices: tla.Tensor,
    topk_ids: tla.Tensor,
    expert,
    valid_count,
    done_flag,
):
    """Compact indices whose top-k ID matches expert and return the count."""
    with tla.vec.func(mode="simd"):
        update = tla.params.UnalignStoreParams(
            post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
        )
        for block in tla.range(0, (valid_count - 1) // 64 + 1, 1):
            active, _ = tla.update_mask(valid_count - block * 64, tla.Int32)
            shape = tla.make_shape(64)
            coord = tla.make_coord(block)
            data = tla.tile_view(indices, shape, coord).load()
            key = tla.tile_view(topk_ids, shape, coord).load()
            selected = tla.cmp(key, expert, "eq", mask=active)
            packed = tla.squeeze(data, selected, record_nbytes=True)
            matched_indices.store(packed, update)
    tla.set_flag(done_flag)
    tla.wait_flag(done_flag)
    return (tla.arch.get_ar() >> tla.Int64(2)).to(tla.Int32)


@dataclass(frozen=True)
class RouteEvents:
    buffer_free: tuple[Any, ...]
    topk_ids_free: Any
    topk_ids_loaded: Any
    gather_done: Any
    put_ready: Any
    put_done: Any


@tla.jit
def publish_routes(
    topk_ids: tla.Tensor,
    routes: tla.Tensor,
    route_counts: tla.Tensor,
    scratch: tla.Pointer,
    rank,
    epoch,
    job,
    jobs,
    events: RouteEvents,
    _layout: DispatchLayout,
    _plan: InputLayout,
):
    """Compact local top-k IDs and publish counts after the route PUTs."""
    experts_per_job = _layout.total_experts // jobs
    extra_experts = _layout.total_experts % jobs
    begin_expert = job * experts_per_job + min(job, extra_experts)
    owned_experts = experts_per_job + (1 if job < extra_experts else 0)
    if owned_experts > 0:
        routes_per_batch = _plan.routes_per_batch
        topk_ids_ub = tla.make_tensor(
            tla.recast_ptr(scratch, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(routes_per_batch), tla.make_stride(1)),
        )
        indices_ub = tla.make_tensor(
            tla.recast_ptr(scratch, dtype=tla.Int32) + routes_per_batch,
            tla.make_layout(tla.make_shape(routes_per_batch), tla.make_stride(1)),
        )
        acc_ub = tla.make_tensor(
            tla.recast_ptr(scratch + _plan.accumulator_offset, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(_plan.accumulator_bytes // 4), tla.make_stride(1)),
        )
        for zero_index in tla.range(0, owned_experts, 1):
            acc_ub[zero_index] = tla.Int32(0)
        for initial_buffer in tla.range(0, _plan.ring_buffers, 1):
            protocol.set_event(initial_buffer, events.buffer_free)
        total_routes = topk_ids.origin_shape[0]
        # 动态 GM 入参的描述符秩与 DMA 调用不匹配，从指针构造 DMA 源视图。
        topk_ids_gm = tla.make_tensor(
            topk_ids.ptr_with_coord,
            tla.make_layout(tla.make_shape(total_routes), tla.make_stride(1)),
        )
        for batch in tla.range(0, (total_routes + routes_per_batch - 1) // routes_per_batch, 1):
            batch_start = batch * routes_per_batch
            valid_routes = min(routes_per_batch, total_routes - batch_start)
            tla.set_flag(events.topk_ids_free)
            tla.wait_flag(events.topk_ids_free)
            topk_ids_dst = tla.tile_view(topk_ids_ub, tla.make_shape(valid_routes), tla.make_coord(0))
            topk_ids_src = tla.tile_view(topk_ids_gm, tla.make_shape(routes_per_batch), tla.make_coord(batch))
            tla.copy(topk_ids_dst, topk_ids_src)
            tla.set_flag(events.topk_ids_loaded)
            tla.wait_flag(events.topk_ids_loaded)
            create_route_indices(indices_ub, batch_start, valid_routes)
            for expert_index in tla.range(0, owned_experts, 1):
                expert = begin_expert + expert_index
                slot = (batch * owned_experts + expert_index) % _plan.ring_buffers
                matched_indices_ub = tla.make_tensor(
                    tla.recast_ptr(
                        scratch + _plan.ring_offset + slot * _plan.ring_bytes,
                        dtype=tla.Int32,
                    ),
                    tla.make_layout(
                        tla.make_shape(_plan.ring_bytes // 4),
                        tla.make_stride(1),
                    ),
                )
                protocol.wait_event(slot, events.buffer_free)
                matched_count = gather_mask(
                    matched_indices_ub,
                    indices_ub,
                    topk_ids_ub,
                    expert,
                    valid_routes,
                    events.gather_done,
                )
                previous = acc_ub[expert_index]
                # C++ copiedCount clamp：每个 token 内 top-k 专家互异。
                copy_count = min(matched_count, max(0, total_routes // _layout.topk - previous))
                acc_ub[expert_index] = previous + copy_count
                tla.set_flag(events.put_ready)
                tla.wait_flag(events.put_ready)
                if copy_count > 0:
                    dst = tla.make_tensor(
                        routes.ptr
                        + (expert % _layout.experts_per_rank * _layout.world + rank) * _layout.slot_elements
                        + previous,
                        tla.make_layout(
                            tla.make_shape(copy_count),
                            tla.make_stride(1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    src = tla.tile_view(matched_indices_ub, tla.make_shape(copy_count), tla.make_coord(0))
                    tla_dist.put_nbi(
                        dst, src, expert // _layout.experts_per_rank, tla_dist.params.MTERemoteCopyParams()
                    )
                protocol.set_event(slot, events.buffer_free)
        for final_buffer in tla.range(0, _plan.ring_buffers, 1):
            protocol.wait_event(final_buffer, events.buffer_free)
        # 先排空所有路由 PUT，再按目标 rank 发布 count 段。
        for encoded_index in tla.range(0, owned_experts, 1):
            acc_ub[encoded_index] = (epoch << ROUTE_COUNT_BITS) | acc_ub[encoded_index]
        offset = tla.Int32(0)
        while offset < owned_experts:
            publish_expert = begin_expert + offset
            length = min(
                owned_experts - offset,
                _layout.experts_per_rank - publish_expert % _layout.experts_per_rank,
            )
            source_ptr = acc_ub.ptr + offset
            if offset % 8 != 0:
                for repack_index in tla.range(0, length, 1):
                    indices_ub[repack_index] = acc_ub[offset + repack_index]
                source_ptr = indices_ub.ptr
            tla.set_flag(events.put_ready)
            tla.wait_flag(events.put_ready)
            local_expert = publish_expert % _layout.experts_per_rank
            if tla.const_expr(_layout.decode):
                count_src = tla.make_tensor(
                    source_ptr,
                    tla.make_layout(
                        tla.make_shape(length),
                        tla.make_stride(1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                count_dst = tla.make_tensor(
                    route_counts.ptr + rank * _layout.count_rank_stride + local_expert,
                    tla.make_layout(
                        tla.make_shape(length),
                        tla.make_stride(1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla_dist.put_nbi(
                    count_dst,
                    count_src,
                    publish_expert // _layout.experts_per_rank,
                    tla_dist.params.MTERemoteCopyParams(compact=True),
                )
            else:
                count_src = tla.make_tensor(
                    source_ptr,
                    tla.make_layout(
                        tla.make_shape(length, 1),
                        tla.make_stride(1, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                count_dst = tla.make_tensor(
                    route_counts.ptr + local_expert * _layout.world + rank,
                    tla.make_layout(
                        tla.make_shape(length, 1),
                        tla.make_stride(_layout.world, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla_dist.put_nbi(
                    count_dst,
                    count_src,
                    publish_expert // _layout.experts_per_rank,
                    tla_dist.params.MTERemoteCopyParams(compact=True),
                )
            if offset % 8 != 0:
                tla.set_flag(events.put_done)
                tla.wait_flag(events.put_done)
            offset += length
        tla.set_flag(events.put_done)
        tla.wait_flag(events.put_done)


@dataclass(frozen=True)
class CountEvents:
    count_loaded: Any
    vector_done: Any
    counts_ready: Any
    prefix_computed: Any
    prefix_written: Any
    snapshot_reusable: Any


@tla.jit
def prepare_count_prefix(
    route_counts: tla.Tensor,
    prefix_out: tla.Tensor,
    experts_out: tla.Tensor,
    count_ready: tla.Tensor,
    scratch: tla.Pointer,
    worker,
    epoch,
    events: CountEvents,
    _layout: DispatchLayout,
) -> None:
    """每个 worker 等待所有路由计数匹配本轮 epoch，再写入自己的输出行。

    prefix_out 保存按本地专家、来源 rank 排列的含当前项前缀和，累计值须小于 2^31。
    experts_out 保存按本 rank 总容量 max_output 裁剪后各专家的行数。

    调用前须清零 count_ready[worker, 0]，提供至少 _layout.count_scratch_bytes 字节的 UB，
    并等待上阶段对该 UB 和复用事件的操作完成。
    """
    count_ptr = tla.recast_ptr(scratch, dtype=tla.Int32)
    expert_ptr = count_ptr + _layout.prefix_bytes // 4
    stale_count_ptr = expert_ptr + _layout.expert_count_bytes // 4
    count_ub = tla.make_tensor(
        count_ptr,
        tla.make_layout(tla.make_shape(_layout.prefix_elements), tla.make_stride(1)),
    )
    count_ub_padded = tla.make_tensor(
        count_ptr,
        tla.make_layout(tla.make_shape(_layout.prefix_bytes // 4), tla.make_stride(1)),
    )
    # Gather 以整张前缀表的起点为基准，使用 64 元素的寄存器宽度。
    prefix_base = tla.make_tensor(count_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    expert_ub = tla.make_tensor(
        expert_ptr,
        tla.make_layout(tla.make_shape(_layout.experts_per_rank), tla.make_stride(1)),
    )
    expert_ub_padded = tla.make_tensor(
        expert_ptr,
        tla.make_layout(tla.make_shape(_layout.expert_count_bytes // 4), tla.make_stride(1)),
    )
    # stale_count_ub[0] 将 SIMD 归约得到的失配数传给标量轮询。
    status_words = COUNT_STATUS_BYTES // 4
    stale_count_ub = tla.make_tensor(
        stale_count_ptr,
        tla.make_layout(tla.make_shape(status_words), tla.make_stride(1)),
    )

    if tla.const_expr(_layout.decode):
        # Decode 重读整张快照，SIMD 同时校验 epoch 并转为专家优先。
        wire_words = _layout.world * _layout.count_rank_stride
        wire_layout = tla.make_layout(
            tla.make_shape(wire_words),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        )
        wire = tla.make_tensor(stale_count_ptr + status_words, wire_layout)
        wire_src = tla.make_tensor(route_counts.ptr, wire_layout)
        stale_count = tla.Int32(1)
        while stale_count != 0:
            tla.copy(wire, wire_src)
            tla.set_flag(events.count_loaded)
            tla.wait_flag(events.count_loaded)
            with tla.vec.func(mode="simd"):
                lanes = tla.arange(dtype=tla.Int32)
                stale_lanes = tla.full(0, tla.Int32)
                all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                for chunk in tla.range(0, (_layout.prefix_elements + 63) // 64, 1):
                    active, _ = tla.update_mask(_layout.prefix_elements - chunk * 64, tla.Int32)
                    index = lanes + chunk * 64
                    if tla.const_expr(_layout.world & (_layout.world - 1) == 0):
                        expert = tla.shift_right(index, _layout.rank_shift)
                    else:
                        widen = tla.params.CastParams(round_mode=tla.params.RoundMode.CAST_NONE)
                        floor = tla.params.CastParams(round_mode=tla.params.RoundMode.CAST_FLOOR)
                        # 乘倒数前加 0.5，避免整除边界因舍入落到上一位专家。
                        values = index.to(tla.Float32, widen) + tla.Float32(0.5)
                        expert = (values * tla.Float32(1.0 / _layout.world)).to(tla.Int32, floor)
                    slots = (index - expert * _layout.world) * _layout.count_rank_stride + expert
                    words = tla.gather(
                        tla.tile_view(wire, tla.make_shape(64), tla.make_coord(0)),
                        slots,
                        mask=active,
                    )
                    epochs = tla.bitwise_and(
                        tla.shift_right(words, ROUTE_COUNT_BITS), tla.full(ROUTE_EPOCH_MASK, tla.Int32)
                    )
                    stale = tla.cmp(epochs, epoch, "ne", mask=active)
                    stale_lanes = stale_lanes + tla.where(stale, tla.full(1, tla.Int32), tla.full(0, tla.Int32))
                    tla.tile_view(count_ub_padded, tla.make_shape(64), tla.make_coord(chunk)).store(
                        tla.bitwise_and(words, tla.full(ROUTE_COUNT_MASK, tla.Int32)),
                        mask=active,
                    )
                stale_count_ub.store(
                    stale_lanes.reduce(tla.ReductionOp.ADD, mask=all_lanes),
                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
            # VECTOR 读完快照后，下一轮 DMA 才能覆盖它。
            tla.set_flag(events.snapshot_reusable)
            tla.wait_flag(events.snapshot_reusable)
            tla.set_flag(events.vector_done)
            tla.wait_flag(events.vector_done)
            stale_count = stale_count_ub[0]
            if stale_count != 0:
                protocol.poll_backoff()
    else:
        # Prefill 先批量检查一次快照。
        count_src = tla.make_tensor(
            route_counts.ptr,
            tla.make_layout(
                tla.make_shape(_layout.prefix_elements),
                tla.make_stride(1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(count_ub, count_src)
        tla.set_flag(events.count_loaded)
        tla.wait_flag(events.count_loaded)
        with tla.vec.func(mode="simd"):
            stale_lanes = tla.full(0, tla.Int32)
            all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            for chunk in tla.range(0, (_layout.prefix_elements + 63) // 64, 1):
                active, _ = tla.update_mask(min(64, _layout.prefix_elements - chunk * 64), tla.Int32)
                check_tile = tla.tile_view(count_ub_padded, tla.make_shape(64), tla.make_coord(chunk))
                words = check_tile.load()
                epochs = tla.bitwise_and(
                    tla.shift_right(words, ROUTE_COUNT_BITS), tla.full(ROUTE_EPOCH_MASK, tla.Int32)
                )
                stale = tla.cmp(epochs, epoch, "ne", mask=active)
                stale_lanes = stale_lanes + tla.where(stale, tla.full(1, tla.Int32), tla.full(0, tla.Int32))
                check_tile.store(
                    tla.bitwise_and(words, tla.full(ROUTE_COUNT_MASK, tla.Int32)),
                    mask=active,
                )
            stale_count_ub.store(
                stale_lanes.reduce(tla.ReductionOp.ADD, mask=all_lanes),
                tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
            )
        tla.set_flag(events.vector_done)
        tla.wait_flag(events.vector_done)
        stale_count = stale_count_ub[0]
        if stale_count != 0:
            # UB 快照已去掉 epoch，从 GM 逐槽 bypass 轮询并修补。
            for slot in tla.range(0, _layout.prefix_elements, 1):
                slot_ptr = route_counts.ptr_with_coord + slot
                word = tla.arch.load_bypass_dcache(slot_ptr)
                while ((word >> ROUTE_COUNT_BITS) & ROUTE_EPOCH_MASK) != epoch:
                    protocol.poll_backoff()
                    word = tla.arch.load_bypass_dcache(slot_ptr)
                count_ub_padded[slot] = word & ROUTE_COUNT_MASK
    # 等标量修补完成，再启动向量扫描。
    tla.set_flag(events.counts_ready)
    tla.wait_flag(events.counts_ready)

    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int32)
        # 按 [本地专家, 来源 rank] 顺序计算整张计数表含当前位置的前缀和。
        carry = tla.full(0, tla.Int32)
        for scan_chunk in tla.range(0, (_layout.prefix_elements + 63) // 64, 1):
            scan_valid = min(64, _layout.prefix_elements - scan_chunk * 64)
            scan_active, _ = tla.update_mask(scan_valid, tla.Int32)
            scan_tile = tla.tile_view(count_ub_padded, tla.make_shape(64), tla.make_coord(scan_chunk))
            values = scan_tile.load()
            for scan_stage in tla.range(0, 6, 1):
                shift = tla.Int32(1) << scan_stage
                if shift < scan_valid:
                    indices = tla.max(lanes, shift) - shift
                    shifted = tla.gather(values, indices)
                    keep = tla.cmp(lanes, shift, "ge")
                    values = values + tla.where(keep, shifted, tla.full(0, tla.Int32))
            values = carry + values
            scan_tile.store(values, mask=scan_active)
            # 将最后一个有效前缀值广播为下一块的向量 carry。
            carry = tla.gather(values, (tla.full(0, tla.Int32) + (scan_valid - 1)))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        # 用 max_output 裁剪相邻专家的累计结束位置，再相减得到每个专家的有效行数。
        previous_vector_end = tla.full(0, tla.Int32)
        first_lane = tla.cmp(lanes, tla.full(0, tla.Int32), "eq")
        for expert_chunk in tla.range(0, (_layout.experts_per_rank + 63) // 64, 1):
            expert_valid = min(64, _layout.experts_per_rank - expert_chunk * 64)
            expert_active, _ = tla.update_mask(expert_valid, tla.Int32)
            gather_indices = (lanes + expert_chunk * 64) * _layout.world + (_layout.world - 1)
            ends = tla.gather(prefix_base, gather_indices, mask=expert_active)
            previous = tla.gather(ends, tla.max(lanes - 1, tla.full(0, tla.Int32)))
            previous = tla.where(first_lane, previous_vector_end, previous)
            expert_values = tla.min(ends, tla.full(_layout.max_output, tla.Int32)) - tla.min(
                previous, tla.full(_layout.max_output, tla.Int32)
            )
            tla.tile_view(expert_ub_padded, tla.make_shape(64), tla.make_coord(expert_chunk)).store(
                expert_values, mask=expert_active
            )
            previous_vector_end = tla.gather(ends, (tla.full(0, tla.Int32) + (expert_valid - 1)))
    tla.set_flag(events.vector_done)
    tla.wait_flag(events.vector_done)
    tla.set_flag(events.prefix_computed)
    tla.wait_flag(events.prefix_computed)
    prefix_dst = tla.make_tensor(
        prefix_out.ptr + worker * _layout.prefix_stride,
        tla.make_layout(
            tla.make_shape(_layout.prefix_elements),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    expert_dst = tla.make_tensor(
        experts_out.ptr + worker * _layout.expert_stride,
        tla.make_layout(
            tla.make_shape(_layout.experts_per_rank),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(prefix_dst, count_ub)
    tla.copy(expert_dst, expert_ub)
    # 通过 MTE3→SCALAR 事件等两份写回完成，再用 bypass store 发布 count_ready。
    tla.set_flag(events.prefix_written)
    tla.wait_flag(events.prefix_written)
    tla.arch.store_bypass_dcache(count_ready.ptr_with_coord + worker * _layout.ready_words, 1)
