# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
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
from examples.mega_moe import protocol
from examples.mega_moe.constants import GMM_TILE_M
from examples.mega_moe.layouts import DispatchLayout


@dataclass(frozen=True)
class DispatchEvents:
    ub_loaded: tuple[Any, ...]
    ub_free: tuple[Any, ...]
    gm_written: Any


@tla.jit
def begin_dispatch(events: DispatchEvents, _layout: DispatchLayout):
    for slot in tla.range_constexpr(_layout.dispatch_buffer_count):
        tla.set_flag(events.ub_free[slot])


@tla.jit
def end_dispatch(events: DispatchEvents, _layout: DispatchLayout):
    for slot in tla.range_constexpr(_layout.dispatch_buffer_count):
        tla.wait_flag(events.ub_free[slot])


@tla.jit
def pe_count(prefix: tla.Tensor, expert, pe, _layout: DispatchLayout):
    index = expert * _layout.world + pe
    previous = tla.Int32(0)
    if index > 0:
        previous = prefix[index - 1]
    return prefix[index] - previous


@tla.jit
def dispatch_pe(ordinal, rank, _layout: DispatchLayout):
    pe = (rank + ordinal) % _layout.world
    if tla.const_expr(0 < _layout.ranks_per_node < _layout.world):
        nodes = _layout.world // _layout.ranks_per_node
        node_offset = ordinal % nodes
        if node_offset < 2:
            node_offset = 1 - node_offset
        node = (rank // _layout.ranks_per_node + node_offset) % nodes
        local = (rank % _layout.ranks_per_node + ordinal // nodes) % _layout.ranks_per_node
        pe = node * _layout.ranks_per_node + local
    return pe


@tla.jit
def pe_cut(prefix: tla.Tensor, expert, rows, total, minimum, maximum, _layout: DispatchLayout):
    """以完整轮数和额外 PE 数表示轮询队列的切点。"""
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
            for search_pe in tla.range(0, _layout.world, 1):
                taken += min(pe_count(prefix, expert, search_pe, _layout), middle)
            if taken <= rows:
                low = middle
            else:
                high = middle
        final_taken = tla.Int32(0)
        for final_pe in tla.range(0, _layout.world, 1):
            final_taken += min(pe_count(prefix, expert, final_pe, _layout), low)
        rounds = low
        extra = rows - final_taken
    return rounds, extra


@tla.jit
def regular_pe_prefix(ordinal, br, be, er, ee):
    return ordinal * (er - br) + min(ordinal, ee) - min(ordinal, be)


@tla.jit
def find_regular_pe_ordinal(br, be, er, ee, row, _layout: DispatchLayout):
    """等额配额直接定位，否则二分查找 PE。"""
    ordinal = tla.Int32(0)
    if be == ee and er != br:
        ordinal = row // (er - br)
    else:
        low, high = tla.Int32(0), tla.Int32(_layout.world)
        while low < high:
            middle = low + (high - low) // 2
            if regular_pe_prefix(middle + 1, br, be, er, ee) <= row:
                low = middle + 1
            else:
                high = middle
        ordinal = low
    return ordinal


@tla.jit
def fetch_dispatch_token(
    packed: tla.Tensor,
    metadata: tla.Tensor,
    record_ptr: tla.Pointer,
    ub_slot,
    route_id,
    row,
    pe,
    events: DispatchEvents,
    _layout: DispatchLayout,
) -> None:
    """发起 token GET，并由 Scalar 直接写出 metadata。"""
    protocol.wait_event(ub_slot, events.ub_free)
    token = route_id // _layout.topk
    record = tla.make_tensor(
        record_ptr + ub_slot * (_layout.record_bytes // 4),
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
    tla_dist.get_nbi(record, source, pe, tla_dist.params.MTERemoteCopyParams())
    protocol.set_event(ub_slot, events.ub_loaded)
    index = row.to(tla.Int64) * tla.Int64(8)
    tla.arch.store_bypass_dcache(metadata.ptr_with_coord + index, pe)
    tla.arch.store_bypass_dcache(metadata.ptr_with_coord + (index + tla.Int64(1)), token)
    tla.arch.store_bypass_dcache(metadata.ptr_with_coord + (index + tla.Int64(2)), route_id % _layout.topk)


@tla.jit
def store_dispatch_token(
    data: tla.Tensor,
    scales: tla.Tensor,
    record_ptr: tla.Pointer,
    ub_slot,
    row,
    events: DispatchEvents,
    _layout: DispatchLayout,
) -> None:
    """按全局输出行写出 token 和 ScaleA。"""
    byte_ptr = tla.recast_ptr(record_ptr + ub_slot * (_layout.record_bytes // 4), dtype=tla.UInt8)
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
    protocol.wait_event(ub_slot, events.ub_loaded)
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
    protocol.set_event(ub_slot, events.ub_free)


@tla.jit
def decode_dispatch_start(prefix: tla.Tensor, expert, base, owned_begin, _layout: DispatchLayout):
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
    prefix: tla.Tensor,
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
        ordinal = find_regular_pe_ordinal(br, be, er, ee, owned_begin - begin, _layout)
        destination = begin + regular_pe_prefix(ordinal, br, be, er, ee)
    else:
        br, be = pe_cut(prefix, expert, begin, total, minimum, maximum, _layout)
        er, ee = pe_cut(prefix, expert, end, total, minimum, maximum, _layout)
    return ordinal, destination, regular, br, be, er, ee


@tla.jit
def dispatch_start(
    prefix: tla.Tensor,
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
    dispatch_ready: tla.Tensor,
    scratch: tla.Pointer,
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
    events: DispatchEvents,
    _layout: DispatchLayout,
) -> None:
    """按 PE 配额搬运本 worker 的行，写回完成后发布就绪行数。"""
    record_ptr = tla.recast_ptr(scratch, dtype=tla.Int32)
    owned_offset, owned_count = schedule.owned_rows(worker, workers, wave, base + begin, end - begin)
    # PE 配额仍按完整 slice 的 begin/end 计算，仅裁剪本 worker 的搬运行范围。
    owned_begin = begin + owned_offset
    owned_end = owned_begin + owned_count
    rank_begin = expert * _layout.world
    ordinal, destination, regular, br, be, er, ee = dispatch_start(
        prefix, expert, base, begin, end, owned_begin, total, minimum, maximum, _layout
    )

    ub_slot = tla.Int32(0)
    pending_row, pending_slot = tla.Int32(-1), tla.Int32(0)
    while ordinal < _layout.world and destination < owned_end:
        pe = ordinal
        source_begin, source_end = tla.Int32(0), tla.Int32(0)
        if tla.const_expr(_layout.decode):
            source_end = prefix[rank_begin + ordinal] - base - destination
        else:
            pe = dispatch_pe(ordinal, rank, _layout)
            if regular == 1:
                source_begin = br + (1 if ordinal < be else 0)
                source_end = er + (1 if ordinal < ee else 0)
            else:
                count = pe_count(prefix, expert, pe, _layout)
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
        source_offset = (expert * _layout.world + pe).to(tla.Int64) * tla.Int64(
            _layout.slot_elements
        ) + source_first.to(tla.Int64)
        for index in tla.range(0, overlap_end - overlap_begin, 1):
            row = base + overlap_begin + index
            fetch_dispatch_token(
                packed,
                metadata,
                record_ptr,
                ub_slot,
                tla.arch.load_bypass_dcache(routes.ptr_with_coord + (source_offset + index.to(tla.Int64))),
                row,
                pe,
                events,
                _layout,
            )
            if pending_row >= 0:
                store_dispatch_token(
                    data,
                    scales,
                    record_ptr,
                    pending_slot,
                    pending_row,
                    events,
                    _layout,
                )
            pending_row, pending_slot = row, ub_slot
            ub_slot = (ub_slot + 1) % _layout.dispatch_buffer_count
        destination = destination_end
        ordinal += 1

    if pending_row >= 0:
        store_dispatch_token(
            data,
            scales,
            record_ptr,
            pending_slot,
            pending_row,
            events,
            _layout,
        )
        tla.set_flag(events.gm_written)
        tla.wait_flag(events.gm_written)
        # 等待 token、ScaleA 和 metadata 的 GM 写入完成，再发布就绪行数。
        tla.data_sync_barrier(tla.params.DsbTarget.GM)
        for tile in tla.range(owned_begin // GMM_TILE_M, (owned_end - 1) // GMM_TILE_M + 1, 1):
            ready_rows = min(owned_end, (tile + 1) * GMM_TILE_M) - max(owned_begin, tile * GMM_TILE_M)
            tla.arch.atomic_add(
                dispatch_ready.ptr + expert * _layout.ready_stride + tile * _layout.ready_words,
                ready_rows,
            )
