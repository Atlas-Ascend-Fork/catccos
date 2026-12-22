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
def load_scale_a(scale, dst, row, k, rows, groups):
    # 沿 K 维分组加载缩放因子，A 按列分组，B 按行分组。
    tile = tla.get_tile(scale, tla.make_coord(row, k // SCALE_GROUP), tla.make_shape(rows, groups))
    tla.copy(tla.make_tensor_like(dst, tile, tla.arch.zZMxScale), tile)


@tla.jit
def load_scale_b(scale, dst, k, col, cols, groups):
    tile = tla.get_tile(scale, tla.make_coord(k // SCALE_GROUP, col), tla.make_shape(groups, cols))
    tla.copy(tla.make_tensor_like(dst, tile, tla.arch.nNMxScale), tile)


@tla.jit
def copy_mx_a_to_l0(a_l0, a_sub, sa_l1, tile_m, tile_k, tile_idx):
    sa_sub = tla.tile_view(sa_l1, tla.make_shape(tile_m, tile_k // SCALE_GROUP), tla.make_coord(0, tile_idx))
    tla.copy(a_l0, a_sub, scale=sa_sub)


@tla.jit
def copy_mx_b_to_l0(b_l0, b_sub, sb_l1, tile_n, tile_k, tile_idx):
    sb_sub = tla.tile_view(sb_l1, tla.make_shape(tile_k // SCALE_GROUP, tile_n), tla.make_coord(tile_idx, 0))
    tla.copy(b_l0, b_sub, scale=sb_sub)


@tla.jit
def copy_mx_to_l0(a_l0, b_l0, a_sub, b_sub, sa_l1, sb_l1, l1TileM, l1TileN, l0_k, l0_tile):
    copy_mx_a_to_l0(a_l0, a_sub, sa_l1, l1TileM, l0_k, l0_tile)
    copy_mx_b_to_l0(b_l0, b_sub, sb_l1, l1TileN, l0_k, l0_tile)
