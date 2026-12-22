# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Copy GM blocks and contiguous rows over MTE, UDMA or RDMA."""

from __future__ import annotations

from catccos import tla_dist
from catlass import tla
from common.comm.tile.remote_copy import comm_tile, put_mte_tile, put_peer_tile


MTE_WORDS = 16 * 1024  # Number of 16-bit words per UB chunk.


@tla.jit
def put_peer_window(
    symm_gm,
    y_gm,
    blockOffsetSrcM,
    commOffsetM,
    m,
    actualCommBlockShape,
    targetRankIdx,
    rankIdx,
    rankSize: tla.Constexpr[int],
    group_size: tla.Constexpr[int],
    network_ub,
):
    gmBlockSrc = comm_tile(symm_gm, tla.make_coord(blockOffsetSrcM, 0), actualCommBlockShape)
    blockOffsetDstM = rankIdx * m + commOffsetM
    gmBlockDst = comm_tile(y_gm, tla.make_coord(blockOffsetDstM, 0), actualCommBlockShape)
    put_peer_tile(gmBlockDst, gmBlockSrc, targetRankIdx, rankIdx, rankSize, group_size, network_ub)


@tla.jit
def put_mte_block(
    symm_gm,
    y_gm,
    blockOffsetSrcM,
    blockOffsetDstM,
    blockOffsetDstN,
    actualBlockShape,
    targetRankIdx,
    scratch,
    copy_done,
):
    gmBlockSrc = comm_tile(symm_gm, tla.make_coord(blockOffsetSrcM, blockOffsetDstN), actualBlockShape)
    gmBlockDst = comm_tile(y_gm, tla.make_coord(blockOffsetDstM, blockOffsetDstN), actualBlockShape)
    put_mte_tile(gmBlockDst, gmBlockSrc, targetRankIdx, scratch, copy_done)


@tla.jit
def _row_ptr(tensor, row, words_per_row):
    offset = row.to(tla.Int64) * words_per_row.to(tla.Int64)
    return tla.recast_ptr(tensor.ptr, dtype=tla.BFloat16) + offset


@tla.jit
def put_peer_rows(src, dst, src_row, dst_row, rows, words_per_row, peer, network_params):
    """Submit contiguous rows as one UDMA or RDMA PUT. The caller owns completion."""
    src_ptr = _row_ptr(src, src_row, words_per_row)
    dst_ptr = _row_ptr(dst, dst_row, words_per_row)
    layout = tla.make_layout(
        tla.make_shape(rows, words_per_row), tla.make_stride(words_per_row, 1), layoutTag=tla.arch.RowMajor
    )
    tla_dist.put_nbi(tla.make_tensor(dst_ptr, layout), tla.make_tensor(src_ptr, layout), peer, network_params)


@tla.jit
def copy_mte_rows(src, dst, src_row, dst_row, rows, words_per_row, peer, mte):
    """Copy contiguous rows in UB-sized chunks. Use peer=None for local staging."""
    src_ptr = _row_ptr(src, src_row, words_per_row)
    dst_ptr = _row_ptr(dst, dst_row, words_per_row)
    scratch, copy_done, copy_ready = mte
    # 按 UB 容量分块搬运，写回完成后再复用缓冲区。
    count = rows * words_per_row
    for chunk in tla.range(0, (count - 1) // MTE_WORDS + 1, 1):
        offset = chunk * MTE_WORDS
        width = min(MTE_WORDS, count - offset)
        layout = tla.make_layout(tla.make_shape(1, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor)
        src_tile = tla.make_tensor(src_ptr + offset.to(tla.Int64), layout)
        dst_tile = tla.make_tensor(dst_ptr + offset.to(tla.Int64), layout)
        if tla.const_expr(peer is None):
            ub = tla.make_tensor_like(scratch, src_tile, tla.arch.RowMajor)
            tla.copy(ub, src_tile)
            tla.set_flag(copy_ready)
            tla.wait_flag(copy_ready)
            tla.copy(dst_tile, ub)
            tla.set_flag(copy_done)
            tla.wait_flag(copy_done)
        else:
            put_mte_tile(dst_tile, src_tile, peer, scratch, copy_done)
