# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FP8 Pack、C++ SendMask 分批路由和 Count/Prefix，所有任务与同步由 DSL 编排。"""

from catlass import tla

from catccos import tla_dist
from examples.mega_moe import protocol
from examples.mega_moe.dispatch import RingFlags, set_ring, wait_ring
from examples.mega_moe.layouts import DispatchLayout, InputLayout, PackLayout


@tla.jit
def zero_ub(ptr, elements):
    target = tla.make_tensor(
        tla.recast_ptr(ptr, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(elements), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simd"):
        for block in tla.range(0, (elements + 63) // 64, 1):
            active, _ = tla.update_mask(elements - block * 64, tla.Int32)
            tla.tile_view(target, tla.make_shape(64), tla.make_coord(block)).store(tla.full(0, tla.Int32), mask=active)


@tla.jit
def initialize_input_scratch(scratch, _plan: InputLayout, tag: tla.Constexpr[str]):
    # C++ SendAndQuantBuffInit：reset 单独清零，mxTemp/xOut0/1/xIn0/1 连续清零。
    zero_ub(scratch + _plan.reset_offset, tla.Int32(_plan.reset_bytes // 4))
    zero_ub(scratch + _plan.mx_offset, tla.Int32((_plan.ring_offset - _plan.mx_offset) // 4))
    ready = tla.flag("input_initialized" + tag, tla.pipes.VECTOR, tla.pipes.MTE2, id=2)
    tla.set_flag(ready)
    tla.wait_flag(ready)


@tla.jit
def pack_tokens(
    x_bytes,
    scale_bytes,
    packed_bytes,
    scratch,
    job,
    jobs,
    _layout: PackLayout,
    tag: tla.Constexpr[str],
):
    """对应 PackFp8LocalTokens；连续 ceil 分区、两个通信记录、逐槽 MTE2/MTE3 事件。"""
    free0 = tla.flag("pack_free_0" + tag, tla.pipes.MTE3, tla.pipes.MTE2, id=0)
    free1 = tla.flag("pack_free_1" + tag, tla.pipes.MTE3, tla.pipes.MTE2, id=1)
    loaded0 = tla.flag("pack_loaded_0" + tag, tla.pipes.MTE2, tla.pipes.MTE3, id=0)
    loaded1 = tla.flag("pack_loaded_1" + tag, tla.pipes.MTE2, tla.pipes.MTE3, id=1)
    tla.set_flag(free0)
    tla.set_flag(free1)
    tokens = x_bytes.origin_shape[0]
    per_job = (tokens + jobs - 1) // jobs
    begin = job * per_job
    count = min(per_job, max(0, tokens - begin))
    for index in tla.range(0, count, 1):
        slot = index % 2
        if slot == 0:
            tla.wait_flag(free0)
        else:
            tla.wait_flag(free1)
        ptr = tla.recast_ptr(scratch + slot * _layout.record_bytes, dtype=tla.UInt8)
        data = tla.make_tensor(
            ptr,
            tla.make_layout(
                tla.make_shape(1, _layout.hidden),
                tla.make_stride(_layout.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        scale = tla.make_tensor(
            ptr + _layout.data_bytes,
            tla.make_layout(
                tla.make_shape(1, _layout.scale_bytes),
                tla.make_stride(_layout.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        record = tla.make_tensor(
            ptr,
            tla.make_layout(
                tla.make_shape(1, _layout.record_bytes),
                tla.make_stride(_layout.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        token = begin + index
        tla.copy(
            data,
            tla.get_tile(x_bytes, tla.make_coord(token, 0), tla.make_shape(1, _layout.hidden)),
        )
        tla.copy(
            scale,
            tla.get_tile(
                scale_bytes,
                tla.make_coord(token, 0),
                tla.make_shape(1, _layout.scale_bytes),
            ),
        )
        if slot == 0:
            tla.set_flag(loaded0)
            tla.wait_flag(loaded0)
        else:
            tla.set_flag(loaded1)
            tla.wait_flag(loaded1)
        tla.copy(
            tla.get_tile(
                packed_bytes,
                tla.make_coord(token, 0),
                tla.make_shape(1, _layout.record_bytes),
            ),
            record,
        )
        if slot == 0:
            tla.set_flag(free0)
        else:
            tla.set_flag(free1)
    tla.wait_flag(free0)
    tla.wait_flag(free1)
    # 输入/Route 共用 UB；C++ 的独立 route buffers 不与 pack 区重叠。


@tla.jit
def create_route_indices(indices, start, valid):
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
def gather_mask(dst, src, count, valid, capacity: tla.Constexpr[int], done, *, keys, expert):
    """Compact Int32 indices whose key matches the expert and publish the count.

    Call from the AIV scalar section with 32-byte-aligned buffers and a static
    input capacity that is a multiple of 256. The destination is a contiguous
    Int32 UB tensor sized for the compacted indices. The caller supplies a free
    V→S flag and orders incoming and outgoing DMA.
    """
    valid = tla.Int32(valid)
    expert = tla.Int32(expert)
    result = tla.Int32(0)
    if valid > 0 and valid <= capacity:
        layout = tla.make_layout(tla.make_shape(capacity), tla.make_stride(1))
        values = tla.make_tensor(src, layout)
        key_tensor = tla.make_tensor(keys, layout)
        with tla.vec.func(mode="simd"):
            update = tla.params.UnalignStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
            )
            for block in tla.range(0, (valid - 1) // 64 + 1, 1):
                active, _ = tla.update_mask(valid - block * 64, tla.Int32)
                coord = tla.make_coord(block)
                shape = tla.make_shape(64)
                data = tla.tile_view(values, shape, coord).load()
                key = tla.tile_view(key_tensor, shape, coord).load()
                selected = tla.cmp(key, expert, "eq", mask=active)
                packed = tla.squeeze(data, selected, record_nbytes=True)
                dst.store(packed, update)
        tla.set_flag(done)
        tla.wait_flag(done)
        result = (tla.arch.get_ar() >> tla.Int64(2)).to(tla.Int32)
    count_word = tla.make_tensor(count, tla.make_layout(tla.make_shape(1), tla.make_stride(1)))
    count_word[0] = result


@tla.jit
def publish_routes(
    topk_ids,
    routes,
    counts,
    rank,
    epoch,
    scratch,
    job,
    jobs,
    _layout: DispatchLayout,
    _plan: InputLayout,
    tag: tla.Constexpr[str],
):
    """Compact local top-k IDs and publish counts after the route PUTs."""
    per_job = _layout.total_experts // jobs
    extra = _layout.total_experts % jobs
    begin = job * per_job + min(job, extra)
    owned = per_job + (1 if job < extra else 0)
    if owned > 0:
        ids = tla.make_tensor(
            tla.recast_ptr(scratch, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(_plan.route_items), tla.make_stride(1)),
        )
        indices = tla.make_tensor(
            tla.recast_ptr(scratch + _plan.route_items * 4, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(_plan.route_items), tla.make_stride(1)),
        )
        acc = tla.make_tensor(
            tla.recast_ptr(scratch + _plan.accumulator_offset, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(_plan.accumulator_bytes // 4), tla.make_stride(1)),
        )
        count_ub = tla.make_tensor(
            tla.recast_ptr(scratch + _plan.mx_offset, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
        )
        free = RingFlags(
            tla.flag("route_free0" + tag, tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
            tla.flag("route_free1" + tag, tla.pipes.MTE3, tla.pipes.VECTOR, id=1),
            tla.flag("route_free2" + tag, tla.pipes.MTE3, tla.pipes.VECTOR, id=2),
            tla.flag("route_free3" + tag, tla.pipes.MTE3, tla.pipes.VECTOR, id=3),
            tla.flag("route_free4" + tag, tla.pipes.MTE3, tla.pipes.VECTOR, id=4),
            tla.flag("route_free5" + tag, tla.pipes.MTE3, tla.pipes.VECTOR, id=5),
        )
        input_free = tla.flag("route_input_free" + tag, tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
        loaded = tla.flag("route_loaded" + tag, tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
        gather_done = tla.flag("route_gather_done" + tag, tla.pipes.VECTOR, tla.pipes.SCALAR, id=2)
        put_ready = tla.flag("route_put_ready" + tag, tla.pipes.SCALAR, tla.pipes.MTE3, id=3)
        sent = tla.flag("route_sent" + tag, tla.pipes.MTE3, tla.pipes.SCALAR, id=3)
        for init_expert in tla.range(0, owned, 1):
            acc[init_expert] = tla.Int32(0)
        for initial_buffer in tla.range(0, _plan.ring_buffers, 1):
            set_ring(initial_buffer, free)
        total = topk_ids.origin_shape[1]
        batch_items = _plan.route_items
        for batch in tla.range(0, (total + batch_items - 1) // batch_items, 1):
            batch_start = batch * batch_items
            valid = min(batch_items, total - batch_start)
            tla.set_flag(input_free)
            tla.wait_flag(input_free)
            if valid > 0:
                ids_dst = tla.make_tensor(
                    ids.ptr,
                    tla.make_layout(
                        tla.make_shape(1, valid),
                        tla.make_stride(batch_items, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                ids_src = tla.make_tensor(
                    topk_ids.ptr + batch_start,
                    tla.make_layout(
                        tla.make_shape(1, valid),
                        tla.make_stride(valid, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla.copy(ids_dst, ids_src)
                tla.set_flag(loaded)
                tla.wait_flag(loaded)
                create_route_indices(indices, batch_start, valid)
            for expert_index in tla.range(0, owned, 1):
                expert = begin + expert_index
                buffer = (batch * owned + expert_index) % _plan.ring_buffers
                slot = tla.recast_ptr(
                    scratch + _plan.ring_offset + buffer * _plan.ring_bytes,
                    dtype=tla.UInt8,
                )
                mask_bytes = _plan.route_items // 8
                out = tla.make_tensor(
                    tla.recast_ptr(slot + mask_bytes, dtype=tla.Int32),
                    tla.make_layout(
                        tla.make_shape((_plan.ring_bytes - mask_bytes) // 4),
                        tla.make_stride(1),
                    ),
                )
                wait_ring(buffer, free)
                n = tla.Int32(0)
                if valid > 0:
                    gather_mask(
                        out,
                        indices.ptr,
                        count_ub.ptr,
                        valid,
                        _plan.route_items,
                        gather_done,
                        keys=ids.ptr,
                        expert=expert,
                    )
                    n = count_ub[0]
                previous = acc[expert_index]
                # C++ copiedCount clamp：每个 token 内 top-k 专家互异。
                n = min(n, max(0, total // _layout.topk - previous))
                acc[expert_index] = previous + n
                tla.set_flag(put_ready)
                tla.wait_flag(put_ready)
                if n > 0:
                    dst = tla.make_tensor(
                        routes.ptr
                        + (expert % _layout.experts_per_rank * _layout.world + rank) * _layout.slot_elements
                        + previous,
                        tla.make_layout(
                            tla.make_shape(1, n),
                            tla.make_stride(_layout.slot_elements, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    src = tla.make_tensor(
                        out.ptr,
                        tla.make_layout(
                            tla.make_shape(1, n),
                            tla.make_stride(n, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    tla_dist.remote_copy(dst, src, peer=expert // _layout.experts_per_rank)
                set_ring(buffer, free)
        for final_buffer in tla.range(0, _plan.ring_buffers, 1):
            wait_ring(final_buffer, free)
        # 先排空所有路由 PUT，再按目标 rank 发布 count 段。
        for encoded_index in tla.range(0, owned, 1):
            acc[encoded_index] = (epoch << 24) | acc[encoded_index]
        offset = tla.Int32(0)
        while offset < owned:
            publish_expert = begin + offset
            length = min(
                owned - offset,
                _layout.experts_per_rank - publish_expert % _layout.experts_per_rank,
            )
            source_ptr = acc.ptr + offset
            if offset % 8 != 0:
                for repack_index in tla.range(0, length, 1):
                    indices[repack_index] = acc[offset + repack_index]
                source_ptr = indices.ptr
            tla.set_flag(put_ready)
            tla.wait_flag(put_ready)
            local_expert = publish_expert % _layout.experts_per_rank
            if tla.const_expr(_layout.decode):
                count_src = tla.make_tensor(
                    source_ptr,
                    tla.make_layout(
                        tla.make_shape(1, length),
                        tla.make_stride(length, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                count_dst = tla.make_tensor(
                    counts.ptr + rank * _layout.count_rank_stride + local_expert,
                    tla.make_layout(
                        tla.make_shape(1, length),
                        tla.make_stride(_layout.count_rank_stride, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla_dist.remote_copy(
                    count_dst,
                    count_src,
                    tla_dist.params.CopyParams(compact=True),
                    peer=publish_expert // _layout.experts_per_rank,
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
                    counts.ptr + local_expert * _layout.world + rank,
                    tla.make_layout(
                        tla.make_shape(length, 1),
                        tla.make_stride(_layout.world, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla_dist.remote_copy(
                    count_dst,
                    count_src,
                    tla_dist.params.CopyParams(compact=True),
                    peer=publish_expert // _layout.experts_per_rank,
                )
            if offset % 8 != 0:
                tla.set_flag(sent)
                tla.wait_flag(sent)
            offset += length
        tla.set_flag(sent)
        tla.wait_flag(sent)


@tla.jit
def scan_step(values, lanes, shift):
    indices = tla.max(lanes, shift) - shift
    shifted = tla.gather(values, indices)
    keep = tla.cmp(lanes, shift, "ge")
    return values + tla.where(keep, shifted, tla.full(0, tla.Int32))


@tla.jit
def prepare_count_prefix(
    counts: tla.Tensor,
    prefix_out: tla.Tensor,
    experts_out: tla.Tensor,
    ready: tla.Tensor,
    worker: tla.Int32,
    epoch: tla.Int32,
    scratch: tla.Pointer,
    _layout: DispatchLayout,
) -> None:
    """每个 worker 读取整张 count 表，把前缀和与专家行数写入自己的工作区行。

    Decode 按 [来源 rank, 本地专家] 排列，每个来源 rank 的起点按 32B 对齐。
    Prefill 按 [本地专家, 来源 rank] 排列。每项为 (epoch << 24) | count，
    零行数也必须匹配本轮 epoch。

    prefix_out 保存含当前位置的 Int32 前缀和（累计值须小于 2^31）。
    experts_out 保存按 max_output 裁剪后的行数。
    调用方提供至少 count_scratch_bytes 的 UB，排空上阶段对 UB 和复用事件的操作，并清零 ready[worker, 0]。
    """
    count_ptr = tla.recast_ptr(scratch, dtype=tla.Int32)
    expert_ptr = count_ptr + _layout.prefix_bytes // 4
    status_ptr = expert_ptr + _layout.expert_count_bytes // 4

    count_ub = tla.make_tensor(
        count_ptr,
        tla.make_layout(tla.make_shape(_layout.count_buffer_bytes // 4), tla.make_stride(1)),
    )
    # Gather 以整张前缀表的起点为基准，使用 64 元素的寄存器宽度。
    prefix_base = tla.make_tensor(count_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    expert_ub = tla.make_tensor(
        expert_ptr,
        tla.make_layout(tla.make_shape(_layout.expert_count_bytes // 4), tla.make_stride(1)),
    )
    # status[0] 将 SIMD 归约得到的失配数传给标量轮询。
    status = tla.make_tensor(
        status_ptr,
        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
    )
    # DMA 只搬运有效项，跳过对齐填充。
    count_dma = tla.make_tensor(
        count_ptr,
        tla.make_layout(
            tla.make_shape(1, _layout.prefix_elements),
            tla.make_stride(_layout.count_buffer_bytes // 4, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    loaded = tla.flag("count_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
    checked = tla.flag("count_checked", tla.pipes.VECTOR, tla.pipes.SCALAR, id=2)
    fixed = tla.flag("count_fixed", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2)
    computed = tla.flag("count_computed", tla.pipes.VECTOR, tla.pipes.MTE3, id=2)
    written = tla.flag("count_written", tla.pipes.MTE3, tla.pipes.SCALAR, id=2)

    if tla.const_expr(_layout.decode):
        # Decode 重读整张快照，SIMD 同时校验 epoch 并转为专家优先。
        wire_words = _layout.world * _layout.count_rank_stride
        wire_layout = tla.make_layout(
            tla.make_shape(1, wire_words),
            tla.make_stride(wire_words, 1),
            layoutTag=tla.arch.RowMajor,
        )
        wire = tla.make_tensor(status_ptr + 64, wire_layout)
        wire_src = tla.make_tensor(counts.ptr, wire_layout)
        stale_count = tla.Int32(1)
        reusable = tla.flag("count_snapshot_reusable", tla.pipes.VECTOR, tla.pipes.MTE2, id=2)
        while stale_count != 0:
            tla.copy(wire, wire_src)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                lanes = tla.arange(dtype=tla.Int32)
                stale_lanes = tla.full(0, tla.Int32)
                all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                wire_flat = tla.make_tensor(
                    wire.ptr,
                    tla.make_layout(tla.make_shape(wire_words), tla.make_stride(1)),
                )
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
                        tla.tile_view(wire_flat, tla.make_shape(64), tla.make_coord(0)),
                        slots,
                        mask=active,
                    )
                    epochs = tla.bitwise_and(tla.shift_right(words, 24), tla.full(255, tla.Int32))
                    stale = tla.cmp(epochs, epoch, "ne", mask=active)
                    stale_lanes = stale_lanes + tla.where(stale, tla.full(1, tla.Int32), tla.full(0, tla.Int32))
                    tla.tile_view(count_ub, tla.make_shape(64), tla.make_coord(chunk)).store(
                        tla.bitwise_and(words, tla.full(0xFFFFFF, tla.Int32)),
                        mask=active,
                    )
                status.store(
                    stale_lanes.reduce(tla.ReductionOp.ADD, mask=all_lanes),
                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
            # VECTOR 读完快照后，下一轮 DMA 才能覆盖它。
            tla.set_flag(reusable)
            tla.wait_flag(reusable)
            tla.set_flag(checked)
            tla.wait_flag(checked)
            stale_count = status[0]
            if stale_count != 0:
                protocol.poll_backoff()
    else:
        # Prefill 先批量检查一次快照。
        count_src = tla.make_tensor(
            counts.ptr,
            tla.make_layout(
                tla.make_shape(1, _layout.prefix_elements),
                tla.make_stride(_layout.prefix_stride, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(count_dma, count_src)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            stale_lanes = tla.full(0, tla.Int32)
            all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            for check_chunk in tla.range(0, (_layout.prefix_elements + 63) // 64, 1):
                check_active, _ = tla.update_mask(min(64, _layout.prefix_elements - check_chunk * 64), tla.Int32)
                check_tile = tla.tile_view(count_ub, tla.make_shape(64), tla.make_coord(check_chunk))
                words = check_tile.load()
                epochs = tla.bitwise_and(tla.shift_right(words, 24), tla.full(255, tla.Int32))
                stale = tla.cmp(epochs, epoch, "ne", mask=check_active)
                stale_lanes = stale_lanes + tla.where(stale, tla.full(1, tla.Int32), tla.full(0, tla.Int32))
                check_tile.store(
                    tla.bitwise_and(words, tla.full(0xFFFFFF, tla.Int32)),
                    mask=check_active,
                )
            status.store(
                stale_lanes.reduce(tla.ReductionOp.ADD, mask=all_lanes),
                tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
            )
        tla.set_flag(checked)
        tla.wait_flag(checked)
        stale_count = status[0]
        if stale_count != 0:
            # UB 快照已去掉 epoch，从 GM 逐槽 bypass 轮询并修补。
            for slot in tla.range(0, _layout.prefix_elements, 1):
                slot_ptr = counts.ptr_with_coord + slot
                word = tla.arch.load_bypass_dcache(slot_ptr)
                while ((word >> 24) & 255) != epoch:
                    protocol.poll_backoff()
                    word = tla.arch.load_bypass_dcache(slot_ptr)
                count_ub[slot] = word & 0xFFFFFF
    # 等标量修补完成，再启动向量扫描。
    tla.set_flag(fixed)
    tla.wait_flag(fixed)

    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int32)
        carry = tla.full(0, tla.Int32)
        for scan_chunk in tla.range(0, (_layout.prefix_elements + 63) // 64, 1):
            valid = min(64, _layout.prefix_elements - scan_chunk * 64)
            scan_active, _ = tla.update_mask(valid, tla.Int32)
            scan_tile = tla.tile_view(count_ub, tla.make_shape(64), tla.make_coord(scan_chunk))
            values = scan_tile.load()
            for scan_stage in tla.range(0, 6, 1):
                shift = tla.Int32(1) << scan_stage
                if shift < valid:
                    values = scan_step(values, lanes, shift)
            values = carry + values
            scan_tile.store(values, mask=scan_active)
            # 将最后一个有效前缀值广播为下一块的向量 carry。
            carry = tla.gather(values, (tla.full(0, tla.Int32) + (valid - 1)))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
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
            tla.tile_view(expert_ub, tla.make_shape(64), tla.make_coord(expert_chunk)).store(
                expert_values, mask=expert_active
            )
            previous_vector_end = tla.gather(ends, (tla.full(0, tla.Int32) + (expert_valid - 1)))
    tla.set_flag(checked)
    tla.wait_flag(checked)
    tla.set_flag(computed)
    tla.wait_flag(computed)
    prefix_dst = tla.make_tensor(
        prefix_out.ptr + worker * _layout.prefix_stride,
        tla.make_layout(
            tla.make_shape(1, _layout.prefix_elements),
            tla.make_stride(_layout.prefix_stride, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    expert_dst = tla.make_tensor(
        experts_out.ptr + worker * _layout.expert_stride,
        tla.make_layout(
            tla.make_shape(1, _layout.experts_per_rank),
            tla.make_stride(_layout.expert_stride, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    expert_dma = tla.make_tensor(
        expert_ptr,
        tla.make_layout(
            tla.make_shape(1, _layout.experts_per_rank),
            tla.make_stride(_layout.expert_count_bytes // 4, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(prefix_dst, count_dma)
    tla.copy(expert_dst, expert_dma)
    # 通过 MTE3→SCALAR 事件等两份写回完成，再用 bypass store 发布 ready。
    tla.set_flag(written)
    tla.wait_flag(written)
    tla.arch.store_bypass_dcache(ready.ptr_with_coord + worker * _layout.ready_words, 1)
