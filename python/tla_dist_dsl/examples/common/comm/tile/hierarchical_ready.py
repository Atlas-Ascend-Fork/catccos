# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Publish and observe completion epochs for hierarchical PUTs."""

from __future__ import annotations

from catccos import tla_dist
from catlass import tla
from common.comm.tile.remote_copy import comm_tile, put_peer_tile, quiet_peer


READY_STRIDE = 16  # One Int32 counter per 64-byte cache line.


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
