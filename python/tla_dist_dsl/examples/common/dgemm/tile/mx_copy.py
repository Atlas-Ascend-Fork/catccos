# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Load paired MX scales and attach their K slices to the corresponding L0 operands."""

from __future__ import annotations

from catlass import tla


SCALE_GROUP = 32


@tla.jit
def load_mx_scales(
    scale_a_gm, scale_b_gm, l1sa, l1sb, blockCoordM, blockOffsetN, k_tile, actualBlockN, l1TileM, scale_k
):
    tensorBlockMxScaleA = tla.tile_view(
        scale_a_gm, tla.make_shape(l1TileM, scale_k), tla.make_coord(blockCoordM, k_tile)
    )
    tensorBlockMxScaleB = tla.get_tile(
        scale_b_gm,
        tla.make_coord(k_tile * scale_k, blockOffsetN),
        tla.make_shape(scale_k, actualBlockN),
    )
    sa_l1 = tla.make_tensor_like(l1sa, tensorBlockMxScaleA, tla.arch.zZMxScale)
    sb_l1 = tla.make_tensor_like(l1sb, tensorBlockMxScaleB, tla.arch.nNMxScale)
    tla.copy(sa_l1, tensorBlockMxScaleA)
    tla.copy(sb_l1, tensorBlockMxScaleB)
    return sa_l1, sb_l1


@tla.jit
def copy_mx_to_l0(a_l0, b_l0, a_sub, b_sub, sa_l1, sb_l1, l1TileM, l1TileN, l0_k, l0_tile):
    sa_sub = tla.tile_view(sa_l1, tla.make_shape(l1TileM, l0_k // SCALE_GROUP), tla.make_coord(0, l0_tile))
    sb_sub = tla.tile_view(sb_l1, tla.make_shape(l0_k // SCALE_GROUP, l1TileN), tla.make_coord(l0_tile, 0))
    tla.copy(a_l0, a_sub, scale=sa_sub)
    tla.copy(b_l0, b_sub, scale=sb_sub)
