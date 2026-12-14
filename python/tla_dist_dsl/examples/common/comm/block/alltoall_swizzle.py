# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Peer order and staging coordinates for column-sliced AllToAll."""

from __future__ import annotations

from catlass import tla
from common import TilingParams


@tla.jit
def ordered_peer(
    order_idx: tla.Int32, rank_idx: tla.Int32, rank_size: tla.Constexpr[int], group_size: tla.Constexpr[int]
):
    """Visit remote groups first, rotate destinations across sources, and visit self last."""
    group_base = (rank_idx // group_size * group_size + (order_idx // group_size + 1) * group_size) % rank_size
    return group_base + (rank_idx % group_size + order_idx % group_size + 1) % group_size


@tla.jit
def comm_swizzle(
    blockCoordM: tla.Int32,
    blockOffsetN: tla.Int32,
    stagePeerBase: tla.Int32,
    commShapeM: tla.Int32,
    firstBlockM: tla.Int32,
    rankIdx: tla.Int32,
    m: tla.Int32,
    chunkN: tla.Int32,
    tiling: TilingParams,
) -> tuple[tla.Int32, tla.Int32, tla.Int32, tla.Int32]:
    """Map an output tile to its peer, staging row and destination coordinates."""
    targetRankIdx = blockOffsetN // chunkN
    blockOffsetSrcM = (stagePeerBase + targetRankIdx) * commShapeM + (blockCoordM - firstBlockM) * tiling.l1_tm
    blockOffsetDstM = rankIdx * m + blockCoordM * tiling.l1_tm
    return targetRankIdx, blockOffsetSrcM, blockOffsetDstM, blockOffsetN % chunkN
