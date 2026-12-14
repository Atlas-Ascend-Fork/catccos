# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Orchestrate AIC production and AIV exchange of column shards through two TX stages."""

from __future__ import annotations

from catccos import tla_dist
from catlass import tla
from common import TilingParams, WORKSPACE_STAGES
from common.comm.block.alltoall_swizzle import comm_swizzle, ordered_peer
from common.comm.block.hierarchical_copy import put_mte_block, put_peer_window
from common.comm.tile.hierarchical_ready import READY_STRIDE, notify_peer, wait_all
from common.comm.tile.remote_copy import quiet_peer
from common.dgemm.block.block_mmad import MmadBuffers, MmadFlags, block_mmad, mmad_swizzle
from common.dgemm.tile.mx_copy import SCALE_GROUP


@tla.jit
def round_tile_range(round_idx: tla.Int32, comm_interval: tla.Int32, row_tiles: tla.Int32):
    """Return the first M tile and the number of valid tiles in this round."""
    first = round_idx * comm_interval
    return first, min(comm_interval, row_tiles - first)


@tla.kernel
def quant_matmul_alltoall(
    a_gm: tla.Tensor,
    b_gm: tla.Tensor,
    scale_a_gm: tla.Tensor,
    scale_b_gm: tla.Tensor,
    symm_gm: tla.Tensor,
    y_gm: tla.Tensor,
    peer_counts: tla.Tensor,
    ready: tla.Tensor,
    rankIdx: tla.Int32,
    epoch: tla.Int32,
    rankSize: tla.Constexpr[int],
    tiling: TilingParams,
) -> None:
    m = a_gm.origin_shape[0]
    k = a_gm.origin_shape[1]
    n = b_gm.origin_shape[1]
    # Each peer owns chunkN columns. One TX stage holds commShapeM rows per peer.
    chunkN = n // rankSize
    l1TileM, l1TileN, l1TileK = tiling.l1_tm, tiling.l1_tn, tiling.l1_tk
    scale_k = l1TileK // SCALE_GROUP
    commShapeM = symm_gm.origin_shape[0] // (WORKSPACE_STAGES * rankSize)
    commInterval = commShapeM // l1TileM
    tilesM = (m + l1TileM - 1) // l1TileM
    tilesPerChunkN = (chunkN + l1TileN - 1) // l1TileN
    tilesN = rankSize * tilesPerChunkN
    commLoops = (tilesM + commInterval - 1) // commInterval
    k_tiles = (k + l1TileK - 1) // l1TileK
    aicoreIdx = tla.arch.block_idx()
    aicoreNum = tla.arch.block_num()

    # Each slot has independent producer/consumer events, as in ReduceScatter.
    slot_released0 = tla.cross_flag("tx_consumed_0", mode=2)
    slot_released1 = tla.cross_flag("tx_consumed_1", mode=2)
    l1_ready = tla.flag("l1_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("l0_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    l1_free = tla.flag("l1_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l0_free = tla.flag("l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    result_ready = tla.flag("result_ready", tla.pipes.CUBE, tla.pipes.FIX)
    result_free = tla.flag("result_free", tla.pipes.FIX, tla.pipes.CUBE)
    if tla.const_expr(tiling.group_size > 0):
        written = tla.flag("peer_written", tla.pipes.FIX, tla.pipes.SCALAR)
        all_sent = tla.cross_flag("all_sent", mode=0)
        if tla.const_expr(tiling.group_size > 1):
            udma_ready = tla.flag("udma_ready", tla.pipes.MTE2, tla.pipes.SCALAR)
    else:
        ready0 = tla.cross_flag("tx_ready_0", mode=2)
        ready1 = tla.cross_flag("tx_ready_1", mode=2)
        copy_done = tla.flag("alltoall_copy_done", tla.pipes.MTE3, tla.pipes.MTE2)

    a_dtype, b_dtype = a_gm.ptr.dtype, b_gm.ptr.dtype
    l1a = tla.allocate(l1TileM * l1TileK, a_dtype, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(l1TileK * l1TileN, b_dtype, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(tiling.l0_tm * tiling.l0_tk, a_dtype, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(tiling.l0_tk * tiling.l0_tn, b_dtype, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tiling.l0_tm * tiling.l0_tn, tla.Float32, tla.AddressSpace.l0c, 1024)
    l1sa, l1sb = None, None
    if tla.const_expr(tiling.use_mx):
        l1sa = tla.allocate(l1TileM * scale_k, tla.Float8E8M0, tla.AddressSpace.l1, 512)
        l1sb = tla.allocate(scale_k * l1TileN, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    buffers = MmadBuffers(l1a, l1b, l0a, l0b, l0c, l1sa, l1sb)
    flags = MmadFlags(l1_free, l0_free, l1_ready, l0_ready, result_ready, result_free)
    if tla.const_expr(tiling.group_size == 0):
        scratch = tla.allocate(l1TileM * l1TileN, tla.BFloat16, tla.AddressSpace.ub, 256)
    network_ub = None
    if tla.const_expr(tiling.group_size > 0):
        # UDMA and RDMA submissions on one AIV share a 256-byte control workspace.
        control_ptr = tla.allocate(256, tla.UInt8, tla.AddressSpace.ub, 32)
        network_ub = tla.make_tensor(
            control_ptr, tla.make_layout(tla.make_shape(1, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor)
        )

    with tla.cube():
        tla.set_flag(result_free)
        for commIdx in tla.range(0, commLoops, 1):
            stageIdx = commIdx % WORKSPACE_STAGES
            if commIdx >= WORKSPACE_STAGES:
                if stageIdx == 0:
                    tla.cross_core_wait_flag(slot_released0, tla.pipes.FIX)
                else:
                    tla.cross_core_wait_flag(slot_released1, tla.pipes.FIX)
            firstBlockM, commRowTiles = round_tile_range(commIdx, commInterval, tilesM)
            tilesPerPeer = commRowTiles * tilesPerChunkN
            for blockIdx in tla.range(aicoreIdx, commRowTiles * tilesN, aicoreNum):
                mmadBlockIdx = blockIdx
                if tla.const_expr(tiling.group_size > 0):
                    # Contiguous task IDs cover one peer. Each contributing AIC publishes once.
                    scheduledRankIdx = ordered_peer(blockIdx // tilesPerPeer, rankIdx, rankSize, tiling.group_size)
                    blockIdxInPeer = blockIdx % tilesPerPeer
                    mmadBlockIdx = (
                        blockIdxInPeer // tilesPerChunkN * tilesN
                        + scheduledRankIdx * tilesPerChunkN
                        + blockIdxInPeer % tilesPerChunkN
                    )
                blockCoordM, blockOffsetN, actualBlockM, actualBlockN = mmad_swizzle(
                    mmadBlockIdx, firstBlockM, tilesN, tilesPerChunkN, chunkN, m, tiling
                )
                targetRankIdx, blockOffsetSrcM, blockOffsetDstM, blockOffsetDstN = comm_swizzle(
                    blockCoordM, blockOffsetN, stageIdx * rankSize, commShapeM, firstBlockM, rankIdx, m, chunkN, tiling
                )
                actualBlockShape = tla.make_shape(actualBlockM, actualBlockN)
                tensorBlockSymm = tla.get_tile(
                    symm_gm, tla.make_coord(blockOffsetSrcM, blockOffsetDstN), actualBlockShape
                )
                acc = block_mmad(
                    a_gm,
                    b_gm,
                    scale_a_gm,
                    scale_b_gm,
                    tensorBlockSymm,
                    blockCoordM,
                    blockOffsetN,
                    actualBlockN,
                    k_tiles,
                    scale_k,
                    buffers,
                    flags,
                    tiling,
                )
                if tla.const_expr(tiling.use_mx):
                    store = tla.params.CopyL0C2DstParams(unit_flag=3)
                else:
                    store = tla.params.CopyL0C2DstParams()
                if targetRankIdx == rankIdx:
                    tensorBlockD = tla.get_tile(
                        y_gm, tla.make_coord(blockOffsetDstM, blockOffsetDstN), actualBlockShape
                    )
                    tla.copy(tensorBlockD, acc, store)
                else:
                    tla.copy(tensorBlockSymm, acc, store)
                    if tla.const_expr(tiling.group_size > 0):
                        if (blockIdx + aicoreNum) // tilesPerPeer != blockIdx // tilesPerPeer:
                            # FIX 写完本 AIC 负责的最后一块，才把该 peer 的生产者计数加一。
                            tla.set_flag(written)
                            tla.wait_flag(written)
                            tla.arch.atomic_add(
                                peer_counts.ptr + (stageIdx * rankSize + targetRankIdx) * READY_STRIDE, 1
                            )
                tla.set_flag(result_free)
            if tla.const_expr(tiling.group_size == 0):
                if stageIdx == 0:
                    tla.cross_core_set_flag(ready0, tla.pipes.FIX)
                else:
                    tla.cross_core_set_flag(ready1, tla.pipes.FIX)
        tla.wait_flag(result_free)

    with tla.vector():
        subcoreIdx = tla.arch.sub_block_idx()
        aivIdx = aicoreIdx * 2 + subcoreIdx
        for commIdx in tla.range(0, commLoops, 1):
            stageIdx = commIdx % WORKSPACE_STAGES
            firstBlockM, commRowTiles = round_tile_range(commIdx, commInterval, tilesM)
            if tla.const_expr(tiling.group_size > 0):
                if commIdx >= WORKSPACE_STAGES:
                    # 仅在即将复用旧发送槽时 quiet：各 AIV 等自己的 peer/QP0 停止读取旧数据，
                    # 再在本卡会合并释放该槽。AIC 收到释放信号后才能用 FIX 覆盖它。
                    for drainIdx in tla.range(aivIdx, rankSize, aicoreNum * 2):
                        drainRankIdx = ordered_peer(drainIdx, rankIdx, rankSize, tiling.group_size)
                        if drainRankIdx != rankIdx:
                            quiet_peer(drainRankIdx, rankIdx, rankSize, tiling.group_size, network_ub)
                    tla.cross_core_set_flag(all_sent, tla.pipes.MTE3)
                    tla.cross_core_wait_flag(all_sent, tla.pipes.MTE3)
                    if stageIdx == 0:
                        tla.cross_core_set_flag(slot_released0, tla.pipes.MTE3)
                    else:
                        tla.cross_core_set_flag(slot_released1, tla.pipes.MTE3)
                commOffsetM = firstBlockM * l1TileM
                actualCommBlockShape = tla.make_shape(min(commRowTiles * l1TileM, m - commOffsetM), chunkN)
                producerCoreCount = min(commRowTiles * tilesPerChunkN, aicoreNum)
                for peerOrderIdx in tla.range(aivIdx, rankSize, aicoreNum * 2):
                    targetRankIdx = ordered_peer(peerOrderIdx, rankIdx, rankSize, tiling.group_size)
                    if targetRankIdx != rankIdx:
                        count = peer_counts.ptr + (stageIdx * rankSize + targetRankIdx) * READY_STRIDE
                        # 该 peer 的生产者全部写完发送槽后，AIV 才能提交网络 PUT。
                        while tla.arch.load_bypass_dcache(count) != producerCoreCount:
                            start = tla.arch.get_system_cycle()
                            while tla.arch.get_system_cycle() - start < tla.Int64(200):
                                pass
                        # This owner clears the counter before releasing the slot for reuse.
                        tla.arch.store_bypass_dcache(count, 0)
                        if tla.const_expr(tiling.group_size > 1):
                            tla.set_flag(udma_ready)
                            tla.wait_flag(udma_ready)
                        blockOffsetSrcM = (stageIdx * rankSize + targetRankIdx) * commShapeM
                        put_peer_window(
                            symm_gm,
                            y_gm,
                            blockOffsetSrcM,
                            commOffsetM,
                            m,
                            actualCommBlockShape,
                            targetRankIdx,
                            rankIdx,
                            rankSize,
                            tiling.group_size,
                            network_ub,
                        )
            else:
                # MTE 路径等对应 AIC 的 FIX 写完当前槽，再从 GM 读取。
                if stageIdx == 0:
                    tla.cross_core_wait_flag(ready0, tla.pipes.MTE2)
                else:
                    tla.cross_core_wait_flag(ready1, tla.pipes.MTE2)
                if subcoreIdx == 0:
                    # The paired AIC produced exactly these grid-stride tiles.
                    for blockIdx in tla.range(aicoreIdx, commRowTiles * tilesN, aicoreNum):
                        blockCoordM, blockOffsetN, actualBlockM, actualBlockN = mmad_swizzle(
                            blockIdx, firstBlockM, tilesN, tilesPerChunkN, chunkN, m, tiling
                        )
                        targetRankIdx, blockOffsetSrcM, blockOffsetDstM, blockOffsetDstN = comm_swizzle(
                            blockCoordM,
                            blockOffsetN,
                            stageIdx * rankSize,
                            commShapeM,
                            firstBlockM,
                            rankIdx,
                            m,
                            chunkN,
                            tiling,
                        )
                        if targetRankIdx != rankIdx:
                            actualBlockShape = tla.make_shape(actualBlockM, actualBlockN)
                            # 等待 MTE3 写回后才复用该 AIV 的 UB。
                            put_mte_block(
                                symm_gm,
                                y_gm,
                                blockOffsetSrcM,
                                blockOffsetDstM,
                                blockOffsetDstN,
                                actualBlockShape,
                                targetRankIdx,
                                scratch,
                                copy_done,
                            )
                if commIdx + WORKSPACE_STAGES < commLoops:
                    if stageIdx == 0:
                        tla.cross_core_set_flag(slot_released0, tla.pipes.MTE3)
                    else:
                        tla.cross_core_set_flag(slot_released1, tla.pipes.MTE3)
        if tla.const_expr(tiling.group_size > 0):
            for notifyIdx in tla.range(aivIdx, rankSize, aicoreNum * 2):
                notifyRankIdx = ordered_peer(notifyIdx, rankIdx, rankSize, tiling.group_size)
                if notifyRankIdx != rankIdx:
                    # 算子收尾：RDMA 在数据后同 QP 发 Ready；UDMA 先 quiet 尾部数据再发 Ready。
                    notify_peer(ready, notifyRankIdx, rankIdx, rankSize, tiling.group_size, network_ub, epoch)
            if aivIdx == 0:
                # AIV 0 等齐所有发送方的 Ready，再结束本卡的接收。
                wait_all(ready, rankIdx, rankSize, epoch)
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(tiling.group_size == 0):
            # 各卡的 AIV 排空本地流水后在这里会合，保证全卡 MTE 写回完成。
            tla_dist.barrier_all()
