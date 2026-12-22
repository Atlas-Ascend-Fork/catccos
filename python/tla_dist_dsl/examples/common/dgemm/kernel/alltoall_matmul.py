# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Overlap windowed AllToAll transfers on AIVs with matrix multiplication on AICs."""

from __future__ import annotations

from dataclasses import dataclass

from catccos import tla_dist
from catlass import tla
from common import TilingParams
from common.comm.block.hierarchical_copy import MTE_WORDS, copy_mte_rows, put_peer_rows
from common.comm.tile.hierarchical_ready import (
    MAX_AIC_COUNT,
    READY_STRIDE,
    load_ticket,
    put_peer_ready,
    read_peer_ticket,
)
from common.dgemm.block.block_mmad import MmadBuffers
from common.dgemm.block.pipelined_mmad import (
    L0_SLOTS,
    L1_STAGES,
    PipelineFlags,
    accumulate_l1_block,
    make_mmad_pipeline,
    slot_event,
)
from common.dgemm.tile.mx_copy import SCALE_GROUP, load_scale_a, load_scale_b


# 为每窗最多 8 条数据 WQE 和 1 条 Ready WQE 预留空间。
UDMA_WINDOW_UB_BYTES = (8 + 1) * 64


@dataclass(frozen=True)
class WindowSources:
    a: tla.Tensor
    b: tla.Tensor
    scale_a: tla.Tensor
    scale_b: tla.Tensor
    recv_a: tla.Tensor
    recv_scale_a: tla.Tensor
    ctrl: tla.Tensor
    rank: tla.Int32
    ticket: tla.Int64
    local_row: tla.Int32
    recv_row: tla.Int32
    slot_rows: tla.Constexpr[int]


@tla.jit
def _peak_work(rows, tile_cols, tile_m, cores, first_core, row_tile, extra_rows, active, parts):
    peak = tla.Int32(0)
    for core in tla.range(0, cores, 1):
        work = tile_m if core < first_core else tla.Int32(0)
        offset = (core + cores - first_core) % cores
        if offset < active:
            for tile in tla.range(offset, parts * tile_cols, active):
                part = tile % parts
                row = part if (tile // parts) % 2 == 0 else parts - 1 - part
                begin = row * row_tile + min(row, extra_rows) * 16
                height = min(rows - begin, row_tile + (16 if row < extra_rows else 0))
                work += (height + 15) // 16 * 16
        peak = max(peak, work)
    return peak


@tla.jit
def _make_tail_schedule(rows, n, first_core, tile_m, tile_n, cores):
    """Split the remaining rows given the first core in the cyclic tile order."""
    tile_rows = (rows + tile_m - 1) // tile_m
    tile_cols = (n + tile_n - 1) // tile_n
    row_tile, extra, active, parts = tile_m, tla.Int32(0), cores, tile_rows

    # 列块等宽时，尝试重新划分尾窗的行块，均衡各核负载。
    if n % tile_n == 0:
        units = (rows + 15) // 16
        light = cores - first_core
        max_calls = (first_core + tile_rows * tile_cols + cores - 1) // cores
        max_parts = min(units, max_calls * light // tile_cols)
        if max_parts >= tile_rows:
            best = _peak_work(rows, tile_cols, tile_m, cores, first_core, row_tile, extra, active, parts)
            for count in tla.range(tile_rows, max_parts + 1, 1):
                size, remainder = units // count * 16, units % count
                peak = _peak_work(rows, tile_cols, tile_m, cores, first_core, size, remainder, light, count)
                if peak < best:
                    best = peak
                    row_tile, extra, active, parts = size, remainder, light, count
    return row_tile, extra, active, parts


@tla.jit
def _prefetch(
    src: WindowSources,
    tile,
    seen_sources,
    per_source,
    step,
    stage,
    scale_stage,
    buffers: MmadBuffers,
    flags: PipelineFlags,
    tiling: TilingParams,
):
    """Prefetch B first, then load A once its source is ready."""
    row, col, rows, cols = tile
    tm, tn, tk = tiling.l1_tm, tiling.l1_tn, tiling.l1_tk
    local_k = src.a.origin_shape[1]

    # 先取本卡分片，再按源 rank 匹配远端 A 分片和 B 的 K 区间。
    index = step // per_source
    remote = index - 1
    source = src.rank if index == 0 else (remote if remote < src.rank else remote + 1)
    k_a = (step % per_source) * tk
    k_b = source * local_k + k_a
    width = min(tk, local_k - k_a)
    groups = tk * tiling.scale_factor_k // SCALE_GROUP

    slot_event(stage, flags.l1b_free, tla.wait_flag)
    b_tile = tla.get_tile(src.b, tla.make_coord(k_b, col), tla.make_shape(width, cols))
    tla.copy(tla.make_tensor_like(buffers.l1b + stage * (tn * tk), b_tile, tla.arch.nZ), b_tile)
    if tla.const_expr(tiling.use_mx):
        if step % tiling.scale_factor_k == 0:
            load_scale_b(src.scale_b, buffers.l1sb + scale_stage * (tn * groups), k_b, col, cols, groups)

    slot_event(stage, flags.l1b_ready, tla.set_flag)

    if index != 0:
        # 每个 AIC 仅在本窗首次读取该来源时等待 Ready。
        mask = tla.Int64(1) << source.to(tla.Int64)
        if (seen_sources & mask) == tla.Int64(0):
            ready = src.ctrl.ptr + source * src.ctrl.origin_shape[1]
            while load_ticket(ready) < src.ticket:
                pass
            seen_sources = seen_sources | mask

    slot_event(stage, flags.l1a_free, tla.wait_flag)
    a_ptr = buffers.l1a + stage * (tm * tk)
    if index == 0:
        local_row = src.local_row + row
        local = tla.get_tile(src.a, tla.make_coord(local_row, k_a), tla.make_shape(rows, width))
        tla.copy(tla.make_tensor_like(a_ptr, local, tla.arch.zN), local)
        if tla.const_expr(tiling.use_mx):
            if step % tiling.scale_factor_k == 0:
                load_scale_a(src.scale_a, buffers.l1sa + scale_stage * (tm * groups), local_row, k_a, rows, groups)
    else:
        remote_row = src.recv_row + remote * src.slot_rows + row
        received = tla.get_tile(src.recv_a, tla.make_coord(remote_row, k_a), tla.make_shape(rows, width))
        tla.copy(tla.make_tensor_like(a_ptr, received, tla.arch.zN), received)
        if tla.const_expr(tiling.use_mx):
            if step % tiling.scale_factor_k == 0:
                load_scale_a(
                    src.recv_scale_a, buffers.l1sa + scale_stage * (tm * groups), remote_row, k_a, rows, groups
                )

    slot_event(stage, flags.l1a_ready, tla.set_flag)
    return seen_sources


@tla.jit
def _copy_shard(copy_rows: tla.Constexpr, src, dst, src_row, dst_row, rows, peer, params, tiling: TilingParams):
    # 以 16 位为单位搬运 A 分片和可选的缩放因子。
    a, scale_a = src
    target, target_scale = dst
    words = a.origin_shape[1]
    if tla.const_expr(tiling.use_mx):
        words = words // 2
    copy_rows(a, target, src_row, dst_row, rows, words, peer, params)
    if tla.const_expr(tiling.use_mx):
        copy_rows(scale_a, target_scale, src_row, dst_row, rows, words // SCALE_GROUP, peer, params)


@tla.kernel
def alltoall_matmul(
    a_gm: tla.Tensor,
    b_gm: tla.Tensor,
    scale_a_gm: tla.Tensor,
    scale_b_gm: tla.Tensor,
    recv_a: tla.Tensor,
    recv_scale_a: tla.Tensor,
    y_gm: tla.Tensor,
    ctrl: tla.Tensor,
    tx_a: tla.Tensor,
    tx_scale_a: tla.Tensor,
    rank_idx: tla.Int32,
    base_ticket: tla.Int64,
    rank_size: tla.Constexpr[int],
    slot_rows: tla.Constexpr[int],
    stages: tla.Constexpr[int],
    tiling: TilingParams,
) -> None:
    m, n = y_gm.origin_shape[0], y_gm.origin_shape[1]
    windows = (m + slot_rows - 1) // slot_rows
    core = tla.arch.block_idx()
    buffers, flags = make_mmad_pipeline(a_gm, b_gm, tiling)
    reads_done = tla.flag("reads_done", tla.pipes.MTE2, tla.pipes.SCALAR)

    frontier_row = 2 * rank_size
    free_row = frontier_row + 1
    done_row = free_row + 1
    credit_row = done_row + MAX_AIC_COUNT

    with tla.cube():
        # AIC 按输出块分工，沿 K 维累加各来源的分片。
        tm, tn, tk = tiling.l1_tm, tiling.l1_tn, tiling.l1_tk
        local_k = a_gm.origin_shape[1]
        per_source = (local_k + tk - 1) // tk
        steps = rank_size * per_source
        cores = tla.arch.block_num()
        tiles_n = (n + tn - 1) // tn

        tail_begin = (windows - 1) * slot_rows
        tail_first = (tail_begin // tm * tiles_n) % cores
        tail_rows, tail_extra, tail_active, tail_parts = _make_tail_schedule(
            m - tail_begin, n, tail_first, tla.Int32(tm), tla.Int32(tn), cores
        )

        stage, l0_slot, scale_stage = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        for i in tla.range_constexpr(L1_STAGES):
            tla.set_flag(flags.l1a_free[i])
            tla.set_flag(flags.l1b_free[i])
        for i in tla.range_constexpr(L0_SLOTS):
            tla.set_flag(flags.l0a_free[i])
            tla.set_flag(flags.l0b_free[i])

        for w in tla.range(0, windows, 1):
            # 按 ticket 选择接收槽，并为当前核分配输出块。
            ticket = base_ticket + w.to(tla.Int64) + tla.Int64(1)
            slot = ((ticket - tla.Int64(1)) % tla.Int64(stages)).to(tla.Int32)
            first_row = w * slot_rows
            rows = min(slot_rows, m - first_row)
            first_core = (first_row // tm * tiles_n) % cores
            row_tile, extra_rows = tla.Int32(tm), tla.Int32(0)
            active_cores, tiles_m = cores, (rows + tm - 1) // tm
            if first_row == tail_begin:
                row_tile, extra_rows = tail_rows, tail_extra
                active_cores, tiles_m = tail_active, tail_parts

            offset = (core + cores - first_core) % cores
            tile_count = tiles_m * tiles_n
            first_tile = offset if offset < active_cores else tile_count

            src = WindowSources(
                a_gm,
                b_gm,
                scale_a_gm,
                scale_b_gm,
                recv_a,
                recv_scale_a,
                ctrl,
                rank_idx,
                ticket,
                rank_idx * m + first_row,
                slot * (rank_size - 1) * slot_rows,
                slot_rows,
            )
            seen = tla.Int64(0)

            for tile in tla.range(first_tile, tile_count, active_cores):
                col_idx, part = tile // tiles_m, tile % tiles_m
                row_idx = part if col_idx % 2 == 0 else tiles_m - 1 - part
                row = row_idx * row_tile + min(row_idx, extra_rows) * 16
                col = col_idx * tn
                height = min(rows - row, row_tile + (16 if row_idx < extra_rows else 0))
                width = min(tn, n - col)
                tile_mn = (row, col, height, width)

                c = tla.get_tile(y_gm, tla.make_coord(first_row + row, col), tla.make_shape(height, width))
                acc = tla.make_tensor_like(buffers.l0c, c, tla.arch.L0Clayout)

                # 计算当前 K 块时预取下一块，累加完所有分片后写回一次。
                seen = _prefetch(
                    src, tile_mn, seen, per_source, tla.Int32(0), stage, scale_stage, buffers, flags, tiling
                )
                for step in tla.range(0, steps, 1):
                    next_stage = (stage + 1) % L1_STAGES
                    next_scale = scale_stage
                    if tla.const_expr(tiling.use_mx):
                        if (step + 1) % tiling.scale_factor_k == 0:
                            next_scale = (scale_stage + 1) % L1_STAGES
                    if step + 1 < steps:
                        seen = _prefetch(
                            src, tile_mn, seen, per_source, step + 1, next_stage, next_scale, buffers, flags, tiling
                        )

                    k_width = min(tk, local_k - (step % per_source) * tk)
                    l0_slot = accumulate_l1_block(
                        acc, height, width, k_width, step, steps, stage, scale_stage, l0_slot, buffers, flags, tiling
                    )
                    stage, scale_stage = next_stage, next_scale

                tla.copy(c, acc, tla.params.CopyL0C2DstParams(unit_flag=3))

            # 各 AIC 读完本窗后上报 Done，空闲核也要上报。
            if first_tile < tile_count:
                tla.set_flag(reads_done)
                tla.wait_flag(reads_done)
            tla.arch.store_bypass_dcache(ctrl.ptr + (done_row + core) * READY_STRIDE, ticket.to(tla.Int32))
            tla.data_sync_barrier(tla.params.DsbTarget.GM)

        for i in tla.range_constexpr(L1_STAGES):
            tla.wait_flag(flags.l1a_free[i])
            tla.wait_flag(flags.l1b_free[i])
        for i in tla.range_constexpr(L0_SLOTS):
            tla.wait_flag(flags.l0a_free[i])
            tla.wait_flag(flags.l0b_free[i])
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        group = tiling.group_size
        worker = 2 * core + tla.arch.sub_block_idx()
        last_ticket = base_ticket + windows.to(tla.Int64)

        # 各远端分片全部就绪后，由协调 AIV 推进 Frontier。
        if worker == rank_size:
            frontier_ptr = ctrl.ptr + frontier_row * READY_STRIDE
            free_ptr = frontier_ptr + READY_STRIDE
            done_ptr = free_ptr + READY_STRIDE
            cubes = tla.arch.block_num()
            frontier = load_ticket(frontier_ptr)
            released = load_ticket(free_ptr)

            while released < last_ticket:
                if frontier < last_ticket:
                    candidate = frontier + tla.Int64(1)
                    for source in tla.range(0, rank_size, 1):
                        if source != rank_idx:
                            ready = load_ticket(ctrl.ptr + source * READY_STRIDE)
                            candidate = min(candidate, ready)
                    if candidate > frontier:
                        frontier = candidate
                        tla.arch.store_bypass_dcache(frontier_ptr, frontier.to(tla.Int32))

                if released < frontier:
                    # Free 只推进到已收齐且所有 AIC 都读完的窗口。
                    consumed = frontier
                    for cube in tla.range(0, cubes, 1):
                        if consumed > released:
                            done = load_ticket(done_ptr + cube * READY_STRIDE)
                            consumed = min(consumed, done)
                    if consumed > released:
                        released = consumed
                        tla.arch.store_bypass_dcache(free_ptr, released.to(tla.Int32))

        # 每个发送 AIV 只负责一个远端 rank。
        if worker < rank_size and worker != rank_idx:
            peer = worker

            scratch, copy_done, copy_ready, mte_visible, network_ub = None, None, None, None, None
            if tla.const_expr(group < rank_size):
                scratch = tla.allocate(MTE_WORDS, tla.BFloat16, tla.AddressSpace.ub, 256)
                copy_done = tla.flag("a2a_ub_free", tla.pipes.MTE3, tla.pipes.MTE2)
                mte_visible = tla.flag("a2a_mte_visible", tla.pipes.MTE3, tla.pipes.SCALAR)
                if tla.const_expr(group > 0):
                    copy_ready = tla.flag("a2a_tx_ready", tla.pipes.MTE2, tla.pipes.MTE3)

            if tla.const_expr(group > 0):
                control_bytes = UDMA_WINDOW_UB_BYTES if tla.const_expr(group > 1) else 256
                control_ptr = tla.allocate(control_bytes, tla.UInt8, tla.AddressSpace.ub, 32)
                network_ub = tla.make_tensor(
                    control_ptr,
                    tla.make_layout(
                        tla.make_shape(1, control_bytes), tla.make_stride(control_bytes, 1), layoutTag=tla.arch.RowMajor
                    ),
                )

            if tla.const_expr(group > 1):
                state = tla_dist.params.SubmitState()
                udma_payload = tla_dist.params.UDMARemoteCopyParams(
                    ub_workspace=network_ub,
                    event_id=0,
                    action=tla_dist.params.Action.DEFER,
                    submit_state=state,
                    op_config=tla_dist.params.UDMAOpConfig(order=tla_dist.params.UDMAOrder.RO),
                )
                udma_ready = tla_dist.params.UDMARemoteCopyParams(
                    ub_workspace=network_ub,
                    event_id=0,
                    action=tla_dist.params.Action.SUBMIT,
                    submit_state=state,
                    op_config=tla_dist.params.UDMAOpConfig(order=tla_dist.params.UDMAOrder.SO),
                )

            if tla.const_expr(group > 0 and group < rank_size):
                rdma = tla_dist.params.RDMARemoteCopyParams(ub_workspace=network_ub, event_id=0)

            inputs = (a_gm, scale_a_gm)
            tx = (tx_a, tx_scale_a)
            rx = (recv_a, recv_scale_a)
            mte = (scratch, copy_done, copy_ready)
            src_in_slot = rank_idx if rank_idx < peer else rank_idx - 1
            slot_count = tla.Int64(stages)
            remote_free = tla.Int64(0)
            quiet_through = base_ticket

            for window in tla.range(0, windows, 1):
                ticket = base_ticket + window.to(tla.Int64) + tla.Int64(1)
                slot = ((ticket - tla.Int64(1)) % slot_count).to(tla.Int32)
                first_row = window * slot_rows
                rows = min(slot_rows, m - first_row)
                src_row = peer * m + first_row
                dst_row = (slot * (rank_size - 1) + src_in_slot) * slot_rows
                ready_row = rank_size + peer
                tx_row = tla.Int32(0)

                if tla.const_expr(group > 0 and group < rank_size):
                    if peer // group != rank_idx // group:
                        # 跨组发送前，先将分片暂存到本地 RDMA 发送槽。
                        tx_peer = peer if peer < (rank_idx // group) * group else peer - group
                        tx_row = (slot * (rank_size - group) + tx_peer) * slot_rows
                        ready_base = ctrl.origin_shape[0] - (rank_size - group) * stages
                        ready_row = ready_base + tx_peer * stages + slot
                        _copy_shard(copy_mte_rows, inputs, tx, src_row, tx_row, rows, None, mte, tiling)
                        tla.set_flag(mte_visible)
                        tla.wait_flag(mte_visible)

                # 复用对端接收槽前，通过 Free 确认旧窗口已释放。
                if ticket > slot_count and remote_free < ticket - slot_count:
                    while remote_free < ticket - slot_count:
                        remote_free = read_peer_ticket(
                            ctrl, free_row, credit_row + peer, peer, rank_idx, rank_size, group, network_ub
                        )
                        if tla.const_expr(group > 0 and group < rank_size):
                            if peer // group != rank_idx // group:
                                quiet_through = ticket - tla.Int64(1)

                if tla.const_expr(group > 0 and group < rank_size):
                    if peer // group != rank_idx // group:
                        # 下一窗要复用本地发送槽时，先等旧传输完成。
                        if ticket < last_ticket and ticket >= slot_count:
                            if ticket - slot_count + tla.Int64(1) > quiet_through:
                                tla_dist.quiet(peer, rdma)
                                quiet_through = ticket - tla.Int64(1)
                        # 在同一条 RDMA 队列上依次发送分片和 Ready。
                        _copy_shard(put_peer_rows, tx, rx, tx_row, dst_row, rows, peer, rdma, tiling)
                        put_peer_ready(ctrl, rank_idx, ready_row, peer, ticket, rdma)

                if tla.const_expr(group > 1):
                    if peer // group == rank_idx // group:
                        # UDMA 将分片和 Ready 一并提交，确保数据先于 Ready 可见。
                        _copy_shard(put_peer_rows, inputs, rx, src_row, dst_row, rows, peer, udma_payload, tiling)
                        put_peer_ready(ctrl, rank_idx, ready_row, peer, ticket, udma_ready)
                        tla_dist.quiet(peer, udma_ready)

                if tla.const_expr(group == 0):
                    # MTE 直写对端，等数据可见后再发布 Ready。
                    _copy_shard(copy_mte_rows, inputs, rx, src_row, dst_row, rows, peer, mte, tiling)
                    tla.set_flag(mte_visible)
                    tla.wait_flag(mte_visible)
                    put_peer_ready(ctrl, rank_idx, ready_row, peer, ticket, None)

            if tla.const_expr(group > 0 and group < rank_size):
                if peer // group != rank_idx // group and quiet_through < last_ticket:
                    tla_dist.quiet(peer, rdma)
