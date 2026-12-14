# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Map a peer window or a strided block to source and destination GM tiles."""

from __future__ import annotations

from catlass import tla
from common.comm.tile.remote_copy import comm_tile, put_mte_tile, put_peer_tile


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
