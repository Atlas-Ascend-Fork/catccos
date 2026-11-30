# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通过 SHMEM 分发 token、metadata 并发布到达计数。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catccos import tla_dist

# isort: split
from catlass import tla

from examples.mega_moe import schedule
from examples.mega_moe.layouts import DispatchLayout


@tla.jit
def peer_count(prefix: tla.Tensor, expert, peer, _layout: DispatchLayout):
    index = expert * _layout.world + peer
    previous = tla.Int32(0)
    if index > 0:
        previous = prefix[index - 1]
    return prefix[index] - previous


@tla.jit
def dispatch_peer(ordinal, rank, _layout: DispatchLayout):
    peer = (rank + ordinal) % _layout.world
    if tla.const_expr(0 < _layout.ranks_per_node < _layout.world):
        nodes = _layout.world // _layout.ranks_per_node
        node_offset = ordinal % nodes
        if node_offset < 2:
            node_offset = 1 - node_offset
        node = (rank // _layout.ranks_per_node + node_offset) % nodes
        local = (rank % _layout.ranks_per_node + ordinal // nodes) % _layout.ranks_per_node
        peer = node * _layout.ranks_per_node + local
    return peer


@tla.jit
def peer_cut(prefix: tla.Tensor, expert, rows, total, minimum, maximum, _layout: DispatchLayout):
    """以完整轮数和额外 peer 数表示轮询队列的切点。"""
    rounds = tla.Int32(0)
    extra = tla.Int32(0)
    if rows >= total:
        rounds = maximum
    elif rows <= minimum * _layout.world:
        rounds = rows // _layout.world
        extra = rows % _layout.world
    else:
        low = rows // _layout.world
        high = maximum
        while low + 1 < high:
            middle = low + (high - low) // 2
            taken = tla.Int32(0)
            for search_peer in tla.range(0, _layout.world, 1):
                taken += min(peer_count(prefix, expert, search_peer, _layout), middle)
            if taken <= rows:
                low = middle
            else:
                high = middle
        final_taken = tla.Int32(0)
        for final_peer in tla.range(0, _layout.world, 1):
            final_taken += min(peer_count(prefix, expert, final_peer, _layout), low)
        rounds = low
        extra = rows - final_taken
    return rounds, extra


@tla.jit
def regular_peer_prefix(ordinal, br, be, er, ee):
    return ordinal * (er - br) + min(ordinal, ee) - min(ordinal, be)


@tla.jit
def find_regular_peer_ordinal(br, be, er, ee, row, _layout: DispatchLayout):
    """等额配额直接定位，否则二分查找 peer。"""
    ordinal = tla.Int32(0)
    if be == ee and er != br:
        ordinal = row // (er - br)
    else:
        low, high = tla.Int32(0), tla.Int32(_layout.world)
        while low < high:
            middle = low + (high - low) // 2
            if regular_peer_prefix(middle + 1, br, be, er, ee) <= row:
                low = middle + 1
            else:
                high = middle
        ordinal = low
    return ordinal


@dataclass(frozen=True)
class RingFlags:
    f0: Any
    f1: Any
    f2: Any
    f3: Any
    f4: Any
    f5: Any


@dataclass(frozen=True)
class DispatchEvents:
    loaded: RingFlags  # MTE2→MTE3：token 可读
    free: RingFlags  # MTE3→MTE2：record 槽可复用
    meta_ready: RingFlags  # SCALAR→MTE3：metadata 可读
    meta_free: RingFlags  # MTE3→SCALAR：metadata 槽可复用
    indices_loaded: Any  # MTE2→SCALAR：索引可读
    atomic_prepared: Any  # SCALAR→MTE3：原子加数就绪
    atomic_done: Any  # MTE3→SCALAR：原子加数区可复用


@tla.jit
def wait_ring(slot, flags: RingFlags) -> None:
    if slot == 0:
        tla.wait_flag(flags.f0)
    elif slot == 1:
        tla.wait_flag(flags.f1)
    elif slot == 2:
        tla.wait_flag(flags.f2)
    elif slot == 3:
        tla.wait_flag(flags.f3)
    elif slot == 4:
        tla.wait_flag(flags.f4)
    else:
        tla.wait_flag(flags.f5)


@tla.jit
def set_ring(slot, flags: RingFlags) -> None:
    if slot == 0:
        tla.set_flag(flags.f0)
    elif slot == 1:
        tla.set_flag(flags.f1)
    elif slot == 2:
        tla.set_flag(flags.f2)
    elif slot == 3:
        tla.set_flag(flags.f3)
    elif slot == 4:
        tla.set_flag(flags.f4)
    else:
        tla.set_flag(flags.f5)


@tla.jit
def fetch_dispatch_token(
    packed: tla.Tensor,
    record_ptr: tla.Pointer,
    meta_ptr: tla.Pointer,
    slot,
    issued,
    q,
    peer,
    events: DispatchEvents,
    _layout: DispatchLayout,
) -> None:
    """将 token 和 metadata 预取到环形槽。"""
    if issued >= _layout.dispatch_buffer_count:
        wait_ring(slot, events.free)
    token = q // _layout.topk
    record = tla.make_tensor(
        record_ptr + slot * (_layout.record_bytes // 4),
        tla.make_layout(
            tla.make_shape(1, _layout.record_bytes // 4),
            tla.make_stride(_layout.record_bytes // 4, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    source = tla.make_tensor(
        packed.ptr + token.to(tla.Int64) * tla.Int64(_layout.record_bytes // 4),
        tla.make_layout(
            tla.make_shape(1, _layout.record_bytes // 4),
            tla.make_stride(_layout.record_bytes // 4, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla_dist.remote_copy(record, source, peer=peer)
    set_ring(slot, events.loaded)
    if issued >= _layout.dispatch_buffer_count:
        wait_ring(slot, events.meta_free)
    meta = tla.make_tensor(
        meta_ptr + slot * 8,
        tla.make_layout(tla.make_shape(8), tla.make_stride(1)),
    )
    meta[0], meta[1], meta[2] = peer, token, q % _layout.topk
    set_ring(slot, events.meta_ready)


@tla.jit
def store_dispatch_token(
    data: tla.Tensor,
    scales: tla.Tensor,
    metadata: tla.Tensor,
    record_ptr: tla.Pointer,
    meta_ptr: tla.Pointer,
    slot,
    row,
    events: DispatchEvents,
    _layout: DispatchLayout,
) -> None:
    """按全局输出行写出 token 和 metadata。"""
    byte_ptr = tla.recast_ptr(record_ptr + slot * (_layout.record_bytes // 4), dtype=tla.UInt8)
    token_ub = tla.make_tensor(
        byte_ptr,
        tla.make_layout(
            tla.make_shape(1, _layout.hidden),
            tla.make_stride(_layout.record_bytes, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    scale_ub = tla.make_tensor(
        byte_ptr + _layout.data_bytes,
        tla.make_layout(
            tla.make_shape(1, _layout.output_scale_bytes),
            tla.make_stride(_layout.record_bytes, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    meta_ub = tla.make_tensor(
        meta_ptr + slot * 8,
        tla.make_layout(tla.make_shape(1, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor),
    )
    wait_ring(slot, events.loaded)
    tla.copy(
        tla.tile_view(data, tla.make_shape(1, _layout.hidden), tla.make_coord(row, 0)),
        token_ub,
    )
    tla.copy(
        tla.tile_view(
            scales,
            tla.make_shape(1, _layout.output_scale_bytes),
            tla.make_coord(row, 0),
        ),
        scale_ub,
    )
    # 两次 MTE3 搬运完成后即可归还 record 槽，让 MTE2 开始下一轮 GET。
    # metadata 位于独立的 UB 槽，不应延迟 record 槽的释放。
    set_ring(slot, events.free)
    wait_ring(slot, events.meta_ready)
    tla.copy(tla.tile_view(metadata, tla.make_shape(1, 8), tla.make_coord(row, 0)), meta_ub)
    # metadata 槽仍须等自己的 DMA 完成，才能交还给 SCALAR 改写。
    set_ring(slot, events.meta_free)


@tla.jit
def append_dispatch_segment(segments, index, peer, row, offset, rows):
    """在标量中追加 peer 段描述，最多六项。"""
    s0, s1, s2, s3, s4, s5 = segments
    if index == 0:
        s0 = (peer, row, offset, rows)
    elif index == 1:
        s1 = (peer, row, offset, rows)
    elif index == 2:
        s2 = (peer, row, offset, rows)
    elif index == 3:
        s3 = (peer, row, offset, rows)
    elif index == 4:
        s4 = (peer, row, offset, rows)
    else:
        s5 = (peer, row, offset, rows)
    return s0, s1, s2, s3, s4, s5


@tla.jit
def flush_dispatch_route_batch(
    packed: tla.Tensor,
    data: tla.Tensor,
    scales: tla.Tensor,
    metadata: tla.Tensor,
    indices: tla.Tensor,
    segments,
    record_ptr: tla.Pointer,
    meta_ptr: tla.Pointer,
    count,
    issued,
    pending_row,
    events: DispatchEvents,
    _layout: DispatchLayout,
):
    """每批等待一次索引 DMA，跨 peer 段复用 token ring。"""
    if count > 0:
        tla.set_flag(events.indices_loaded)
        tla.wait_flag(events.indices_loaded)
        for segment in tla.range_constexpr(6):
            if segment < count:
                peer, dst_row, offset, rows = segments[segment]
                for index in tla.range(0, rows, 1):
                    slot = issued % _layout.dispatch_buffer_count
                    q = indices[offset + index]
                    # 先发起下一次 GET，再写出上一条。
                    fetch_dispatch_token(
                        packed,
                        record_ptr,
                        meta_ptr,
                        slot,
                        issued,
                        q,
                        peer,
                        events,
                        _layout,
                    )
                    if pending_row >= 0:
                        store_dispatch_token(
                            data,
                            scales,
                            metadata,
                            record_ptr,
                            meta_ptr,
                            (issued - 1) % _layout.dispatch_buffer_count,
                            pending_row,
                            events,
                            _layout,
                        )
                    pending_row = dst_row + index
                    issued += 1
    return issued, pending_row


@tla.jit
def decode_dispatch_start(prefix, expert, base, owned_begin, _layout: DispatchLayout):
    rank_begin = expert * _layout.world
    left, right = tla.Int32(0), tla.Int32(_layout.world)
    while left < right:
        middle = (left + right) // 2
        if prefix[rank_begin + middle] <= base + owned_begin:
            left = middle + 1
        else:
            right = middle
    destination = tla.Int32(0)
    if rank_begin + left > 0:
        destination = prefix[rank_begin + left - 1]
    return left, destination - base


@tla.jit
def prefill_dispatch_start(
    prefix,
    expert,
    begin,
    end,
    owned_begin,
    total,
    minimum,
    maximum,
    _layout: DispatchLayout,
):
    zero = tla.Int32(0)
    regular, ordinal, br, be, er, ee = zero, zero, zero, zero, zero, zero
    destination = begin
    regular_limit = minimum * _layout.world
    if begin < end and end <= regular_limit:  # noqa: PLR1716 - DSL conditions
        regular = tla.Int32(1)
        br, be, er, ee = (
            begin // _layout.world,
            begin % _layout.world,
            end // _layout.world,
            end % _layout.world,
        )
        ordinal = find_regular_peer_ordinal(br, be, er, ee, owned_begin - begin, _layout)
        destination = begin + regular_peer_prefix(ordinal, br, be, er, ee)
    else:
        br, be = peer_cut(prefix, expert, begin, total, minimum, maximum, _layout)
        er, ee = peer_cut(prefix, expert, end, total, minimum, maximum, _layout)
    return ordinal, destination, regular, br, be, er, ee


@tla.jit
def dispatch_start(
    prefix,
    expert,
    base,
    begin,
    end,
    owned_begin,
    total,
    minimum,
    maximum,
    _layout: DispatchLayout,
):
    if tla.const_expr(_layout.decode):
        first, row = decode_dispatch_start(prefix, expert, base, owned_begin, _layout)
        zero = tla.Int32(0)
        state = first, row, zero, zero, zero, zero, zero
    else:
        state = prefill_dispatch_start(prefix, expert, begin, end, owned_begin, total, minimum, maximum, _layout)
    return state


@tla.jit
def dispatch_expert_slice_scratch(
    packed: tla.Tensor,
    routes: tla.Tensor,
    prefix: tla.Tensor,
    data: tla.Tensor,
    scales: tla.Tensor,
    metadata: tla.Tensor,
    ready: tla.Tensor,
    rank,
    worker,
    workers,
    wave,
    expert,
    base,
    begin,
    end,
    total,
    minimum,
    maximum,
    scratch: tla.Pointer,
    _layout: DispatchLayout,
) -> None:
    """按 peer 配额分配切片，用 2～6 槽 ring 搬运 token。"""
    # UB：路由索引 → token ring → 原子加数 → metadata ring。

    route_ptr = tla.recast_ptr(scratch, dtype=tla.Int32)
    record_ptr = tla.recast_ptr(scratch + _layout.route_items_per_batch * 4, dtype=tla.Int32)
    atomic_ptr = record_ptr + _layout.dispatch_buffer_count * (_layout.record_bytes // 4)
    meta_ptr = atomic_ptr + _layout.expert_count_bytes // 4
    indices = tla.make_tensor(
        route_ptr,
        tla.make_layout(tla.make_shape(_layout.route_items_per_batch), tla.make_stride(1)),
    )
    empty_segment = (tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0))
    segments = (empty_segment,) * 6
    atomic_value = tla.make_tensor(atomic_ptr, tla.make_layout(tla.make_shape(8), tla.make_stride(1)))
    events = DispatchEvents(
        RingFlags(
            tla.flag("dispatch_loaded0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
            tla.flag("dispatch_loaded1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
            tla.flag("dispatch_loaded2", tla.pipes.MTE2, tla.pipes.MTE3, id=2),
            tla.flag("dispatch_loaded3", tla.pipes.MTE2, tla.pipes.MTE3, id=3),
            tla.flag("dispatch_loaded4", tla.pipes.MTE2, tla.pipes.MTE3, id=4),
            tla.flag("dispatch_loaded5", tla.pipes.MTE2, tla.pipes.MTE3, id=5),
        ),
        RingFlags(
            tla.flag("dispatch_free0", tla.pipes.MTE3, tla.pipes.MTE2, id=0),
            tla.flag("dispatch_free1", tla.pipes.MTE3, tla.pipes.MTE2, id=1),
            tla.flag("dispatch_free2", tla.pipes.MTE3, tla.pipes.MTE2, id=2),
            tla.flag("dispatch_free3", tla.pipes.MTE3, tla.pipes.MTE2, id=3),
            tla.flag("dispatch_free4", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
            tla.flag("dispatch_free5", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        ),
        RingFlags(
            tla.flag("dispatch_meta_ready0", tla.pipes.SCALAR, tla.pipes.MTE3, id=0),
            tla.flag("dispatch_meta_ready1", tla.pipes.SCALAR, tla.pipes.MTE3, id=1),
            tla.flag("dispatch_meta_ready2", tla.pipes.SCALAR, tla.pipes.MTE3, id=2),
            tla.flag("dispatch_meta_ready3", tla.pipes.SCALAR, tla.pipes.MTE3, id=3),
            tla.flag("dispatch_meta_ready4", tla.pipes.SCALAR, tla.pipes.MTE3, id=4),
            tla.flag("dispatch_meta_ready5", tla.pipes.SCALAR, tla.pipes.MTE3, id=5),
        ),
        RingFlags(
            tla.flag("dispatch_meta_free0", tla.pipes.MTE3, tla.pipes.SCALAR, id=0),
            tla.flag("dispatch_meta_free1", tla.pipes.MTE3, tla.pipes.SCALAR, id=1),
            tla.flag("dispatch_meta_free2", tla.pipes.MTE3, tla.pipes.SCALAR, id=2),
            tla.flag("dispatch_meta_free3", tla.pipes.MTE3, tla.pipes.SCALAR, id=3),
            tla.flag("dispatch_meta_free4", tla.pipes.MTE3, tla.pipes.SCALAR, id=4),
            tla.flag("dispatch_meta_free5", tla.pipes.MTE3, tla.pipes.SCALAR, id=5),
        ),
        tla.flag("dispatch_indices_loaded", tla.pipes.MTE2, tla.pipes.SCALAR, id=0),
        tla.flag("dispatch_atomic_prepared", tla.pipes.SCALAR, tla.pipes.MTE3, id=6),
        tla.flag("dispatch_atomic_done", tla.pipes.MTE3, tla.pipes.SCALAR, id=6),
    )

    owned_offset, owned_count = schedule.owned_rows(worker, workers, wave, base + begin, end - begin)
    # peer 配额仍按完整 slice 的 begin/end 计算，仅裁剪本 worker 的搬运行范围。
    owned_begin = begin + owned_offset
    owned_end = owned_begin + owned_count
    rank_begin = expert * _layout.world
    ordinal, destination, regular, br, be, er, ee = dispatch_start(
        prefix, expert, base, begin, end, owned_begin, total, minimum, maximum, _layout
    )

    issued, pending_row = tla.Int32(0), tla.Int32(-1)
    # 每批最多六个 peer 段；batch_items 包含对齐 padding。
    batch_count, batch_items = tla.Int32(0), tla.Int32(0)
    while ordinal < _layout.world and destination < owned_end:
        peer = ordinal
        source_begin, source_end = tla.Int32(0), tla.Int32(0)
        if tla.const_expr(_layout.decode):
            source_end = prefix[rank_begin + ordinal] - base - destination
        else:
            peer = dispatch_peer(ordinal, rank, _layout)
            if regular == 1:
                source_begin = br + (1 if ordinal < be else 0)
                source_end = er + (1 if ordinal < ee else 0)
            else:
                count = peer_count(prefix, expert, peer, _layout)
                source_begin = min(count, br)
                source_end = min(count, er)
                if count > br and be > 0:
                    source_begin += 1
                    be -= 1
                if count > er and ee > 0:
                    source_end += 1
                    ee -= 1
        destination_end = destination + source_end - source_begin
        overlap_begin = max(destination, owned_begin)
        overlap_end = min(destination_end, owned_end)
        source_first = source_begin + overlap_begin - destination
        consumed = tla.Int32(0)
        while consumed < overlap_end - overlap_begin:
            take = min(_layout.route_items_per_batch, overlap_end - overlap_begin - consumed)
            padded = (take + 7) // 8 * 8
            capacity = tla.Int32(_layout.route_items_per_batch)
            if batch_count == 6 or batch_items + padded > capacity:
                issued, pending_row = flush_dispatch_route_batch(
                    packed,
                    data,
                    scales,
                    metadata,
                    indices,
                    segments,
                    record_ptr,
                    meta_ptr,
                    batch_count,
                    issued,
                    pending_row,
                    events,
                    _layout,
                )
                batch_count, batch_items = tla.Int32(0), tla.Int32(0)
            index_src = tla.make_tensor(
                routes.ptr
                + (expert * _layout.world + peer).to(tla.Int64) * tla.Int64(_layout.slot_elements)
                + source_first.to(tla.Int64)
                + consumed.to(tla.Int64),
                tla.make_layout(
                    tla.make_shape(1, take),
                    tla.make_stride(_layout.slot_elements, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            index_ub = tla.make_tensor(
                route_ptr + batch_items,
                tla.make_layout(
                    tla.make_shape(1, take),
                    tla.make_stride(_layout.route_items_per_batch, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(index_ub, index_src)
            segments = append_dispatch_segment(
                segments,
                batch_count,
                peer,
                base + overlap_begin + consumed,
                batch_items,
                take,
            )
            batch_count += 1
            batch_items += padded
            consumed += take
        destination = destination_end
        ordinal += 1

    issued, pending_row = flush_dispatch_route_batch(
        packed,
        data,
        scales,
        metadata,
        indices,
        segments,
        record_ptr,
        meta_ptr,
        batch_count,
        issued,
        pending_row,
        events,
        _layout,
    )
    if pending_row >= 0:
        store_dispatch_token(
            data,
            scales,
            metadata,
            record_ptr,
            meta_ptr,
            (issued - 1) % _layout.dispatch_buffer_count,
            pending_row,
            events,
            _layout,
        )
    for slot in tla.range(0, min(issued, _layout.dispatch_buffer_count), 1):
        # record 和 metadata 分别排空，两者完成后才能发布整行的到达计数。
        wait_ring(slot, events.free)
        wait_ring(slot, events.meta_free)

    # 所有本核行写出后，才发布 M256 到达计数。
    if owned_begin < owned_end:
        first_tile = owned_begin // 256
        last_tile = (owned_end - 1) // 256
        for tile in tla.range(first_tile, last_tile + 1, 1):
            atomic_value[0] = min(owned_end, (tile + 1) * 256) - max(owned_begin, tile * 256)
            tla.set_flag(events.atomic_prepared)
            tla.wait_flag(events.atomic_prepared)
            dst = tla.make_tensor(
                ready.ptr + expert * _layout.ready_stride + tile * _layout.ready_words,
                tla.make_layout(
                    tla.make_shape(1, 1),
                    tla.make_stride(8, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            src = tla.make_tensor(
                atomic_ptr,
                tla.make_layout(
                    tla.make_shape(1, 1),
                    tla.make_stride(8, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(
                dst,
                src,
                tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD),
            )
            tla.set_flag(events.atomic_done)
            tla.wait_flag(events.atomic_done)


@tla.jit
def reload_dispatch_prefix(prefix: tla.Tensor, ub_ptr: tla.Pointer, worker, expert, _layout: DispatchLayout):
    """加载专家及其前一项 prefix，起点按 32B 向下对齐。"""
    start = max(0, expert * _layout.world - 1) // 8 * 8
    length = (expert + 1) * _layout.world - start
    ptr = tla.recast_ptr(ub_ptr, dtype=tla.Int32)
    # 保留全局索引偏移，恢复后仍按 expert×world+peer 访问。
    dst = tla.make_tensor(
        ptr + start,
        tla.make_layout(
            tla.make_shape(1, length),
            tla.make_stride(_layout.prefix_bytes // 4, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    src = tla.make_tensor(
        prefix.ptr + worker.to(tla.Int64) * tla.Int64(_layout.prefix_stride) + start.to(tla.Int64),
        tla.make_layout(
            tla.make_shape(1, length),
            tla.make_stride(_layout.prefix_stride, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    loaded = tla.flag("dispatch_prefix_loaded", tla.pipes.MTE2, tla.pipes.SCALAR, id=0)
    tla.copy(dst, src)
    tla.set_flag(loaded)
    tla.wait_flag(loaded)
