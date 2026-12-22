# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Publish and observe completion epochs and window tickets for hierarchical transfers."""

from __future__ import annotations

from catccos import tla_dist
from catlass import tla
from common.comm.tile.remote_copy import comm_tile, get_peer_tile, put_peer_tile, quiet_peer


READY_STRIDE = 16  # One Int32 counter per 64-byte cache line.
MAX_AIC_COUNT = 128  # Maximum number of per-core completion counters reserved by the host.


@tla.jit
def notify_peer(
    ready, peer, rank_idx, rank_size: tla.Constexpr[int], group_size: tla.Constexpr[int], network_ub, epoch
):
    """Publish the epoch on the payload QP, then drain the Ready PUT."""
    # 收尾时 RDMA 用同一条有序 QP0 依次写数据和 Ready，接收方看到 Ready 即可消费本源的数据。
    if tla.const_expr(group_size > 1):
        if peer // group_size == rank_idx // group_size:
            # UDMA 不能依靠提交顺序保证可见性，必须等尾部窗口写完，再发送 Ready。
            tla_dist.quiet(peer, tla_dist.params.UDMARemoteCopyParams())
    src = comm_tile(ready, tla.make_coord(rank_size + peer, 0), tla.make_shape(1, 1))
    dst = comm_tile(ready, tla.make_coord(rank_idx, 0), tla.make_shape(1, 1))
    tla.arch.store_bypass_dcache(src.ptr_with_coord, epoch)
    put_peer_tile(dst, src, peer, rank_idx, rank_size, group_size, network_ub)
    # 等 Ready 的 PUT 完成后再退出，下一次执行才可覆盖它的源地址。
    quiet_peer(peer, rank_idx, rank_size, group_size, network_ub)


@tla.jit
def wait_all(ready, rankIdx, rankSize: tla.Constexpr[int], epoch):
    """Wait for all non-local senders to publish this epoch."""
    # 本卡等齐所有源 rank 的 epoch 后，整块 AllToAll 输出才可消费。
    for sourceRankIdx in tla.range(0, rankSize, 1):
        if sourceRankIdx != rankIdx:
            flag = comm_tile(ready, tla.make_coord(sourceRankIdx, 0), tla.make_shape(1, 1))
            tla_dist.wait_op(flag, tla_dist.CMP_GE, epoch)


@tla.jit
def load_ticket(ptr):
    # 按无符号 32 位数读取窗口进度。
    return tla.arch.load_bypass_dcache(ptr).to(tla.Int64) & tla.Int64(0xFFFFFFFF)


@tla.jit
def read_peer_ticket(
    ctrl, src_row, local_row, peer, rank_idx, rank_size: tla.Constexpr[int], group_size: tla.Constexpr[int], network_ub
):
    """Read a ticket from the peer's control buffer directly or through a completed QP0 GET."""
    src = comm_tile(ctrl, tla.make_coord(src_row, 0), tla.make_shape(1, 1))
    if tla.const_expr(group_size == 0):
        value = load_ticket(tla_dist.shmem_ptr(src.ptr_with_coord, peer))
    else:
        local = comm_tile(ctrl, tla.make_coord(local_row, 0), tla.make_shape(1, 1))
        get_peer_tile(local, src, peer, rank_idx, rank_size, group_size, network_ub)
        quiet_peer(peer, rank_idx, rank_size, group_size, network_ub)
        value = load_ticket(local.ptr_with_coord)
    return value


@tla.jit
def put_peer_ready(ctrl, dst_row, src_row, peer, ticket, network_params):
    """Publish the Ready ticket to the peer through a direct store or the caller's ordered PUT."""
    dst = comm_tile(ctrl, tla.make_coord(dst_row, 0), tla.make_shape(1, 1))
    if tla.const_expr(network_params is None):
        remote = tla_dist.shmem_ptr(dst.ptr_with_coord, peer)
        tla.arch.store_bypass_dcache(remote, ticket.to(tla.Int32))
    else:
        src = comm_tile(ctrl, tla.make_coord(src_row, 0), tla.make_shape(1, 1))
        tla.arch.store_bypass_dcache(src.ptr_with_coord, ticket.to(tla.Int32))
        tla.data_sync_barrier(tla.params.DsbTarget.GM)
        tla_dist.put_nbi(dst, src, peer, network_params)
