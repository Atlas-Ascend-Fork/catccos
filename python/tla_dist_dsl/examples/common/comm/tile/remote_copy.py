# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tile transfers over MTE, UDMA and RDMA."""

from __future__ import annotations

from catccos import tla_dist
from catlass import tla


@tla.jit
def comm_tile(tensor, coord, shape):
    """Describe a bounded tile of a row-major GM buffer for SHMEM lowering."""
    layout = tla.make_layout(shape, tla.make_stride(tensor.stride[0], 1), layoutTag=tla.arch.RowMajor)
    return tla.make_tensor(tensor.ptr, layout, coord=coord)


@tla.jit
def put_peer_tile(
    dst: tla.Tensor,
    src: tla.Tensor,
    peer: tla.Int32,
    rank_idx: tla.Int32,
    rank_size: tla.Constexpr[int],
    group_size: tla.Constexpr[int],
    network_ub,
):
    """Submit a PUT to this peer on QP0. The caller owns completion."""
    if tla.const_expr(group_size < rank_size):
        if peer // group_size != rank_idx // group_size:
            rdma = tla_dist.params.RDMARemoteCopyParams(ub_workspace=network_ub, event_id=0)
            tla_dist.put_nbi(dst, src, peer, rdma)
    if tla.const_expr(group_size > 1):
        if peer // group_size == rank_idx // group_size:
            udma = tla_dist.params.UDMARemoteCopyParams(ub_workspace=network_ub, event_id=0)
            tla_dist.put_nbi(dst, src, peer, udma)


@tla.jit
def get_peer_tile(
    dst: tla.Tensor,
    src: tla.Tensor,
    peer: tla.Int32,
    rank_idx: tla.Int32,
    rank_size: tla.Constexpr[int],
    group_size: tla.Constexpr[int],
    network_ub,
):
    # 同组走 UDMA，跨组走 RDMA，调用方用 quiet 等待读取完成。
    if tla.const_expr(group_size < rank_size):
        if peer // group_size != rank_idx // group_size:
            rdma = tla_dist.params.RDMARemoteCopyParams(ub_workspace=network_ub, event_id=0)
            tla_dist.get_nbi(dst, src, peer, rdma)
    if tla.const_expr(group_size > 1):
        if peer // group_size == rank_idx // group_size:
            udma = tla_dist.params.UDMARemoteCopyParams(ub_workspace=network_ub, event_id=0)
            tla_dist.get_nbi(dst, src, peer, udma)


@tla.jit
def quiet_peer(peer, rank_idx, rank_size: tla.Constexpr[int], group_size: tla.Constexpr[int], network_ub):
    """Wait for previously submitted GETs and PUTs on this peer's QP0."""
    if tla.const_expr(group_size < rank_size):
        if peer // group_size != rank_idx // group_size:
            rdma = tla_dist.params.RDMARemoteCopyParams(ub_workspace=network_ub, event_id=0)
            tla_dist.quiet(peer, rdma)
    if tla.const_expr(group_size > 1):
        if peer // group_size == rank_idx // group_size:
            tla_dist.quiet(peer, tla_dist.params.UDMARemoteCopyParams())


@tla.jit
def put_mte_tile(dst, src, peer, scratch, copy_done):
    """Reuse one UB tile across consecutive remote GM writes."""
    ub = tla.make_tensor_like(scratch, src, tla.arch.RowMajor)
    params = tla_dist.params.MTERemoteCopyParams(ub_workspace=ub, event_id=0)
    tla_dist.put_nbi(dst, src, peer, params)
    # MTE3 写回结束后，MTE2 才能把下一块数据载入同一块 UB。
    tla.set_flag(copy_done)
    tla.wait_flag(copy_done)
