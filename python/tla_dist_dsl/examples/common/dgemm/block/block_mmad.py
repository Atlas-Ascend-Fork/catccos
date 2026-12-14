# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Schedule and accumulate a single output block through the L1 and L0 pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from catlass import tla
from catlass import types as tla_types
from common import TilingParams
from common.dgemm.tile.mx_copy import load_mx_scales, copy_mx_to_l0


@dataclass(frozen=True)
class MmadBuffers:
    l1a: tla.Pointer
    l1b: tla.Pointer
    l0a: tla.Pointer
    l0b: tla.Pointer
    l0c: tla.Pointer
    l1sa: tla.Pointer | None
    l1sb: tla.Pointer | None


@dataclass(frozen=True)
class MmadFlags:
    l1_free: tla_types.TlaFlag
    l0_free: tla_types.TlaFlag
    l1_ready: tla_types.TlaFlag
    l0_ready: tla_types.TlaFlag
    result_ready: tla_types.TlaFlag
    result_free: tla_types.TlaFlag


@tla.jit
def mmad_swizzle(
    blockIdx: tla.Int32,
    firstBlockM: tla.Int32,
    tilesN: tla.Int32,
    tilesPerChunkN: tla.Int32,
    chunkN: tla.Int32,
    m: tla.Int32,
    tiling: TilingParams,
) -> tuple[tla.Int32, tla.Int32, tla.Int32, tla.Int32]:
    """Map a row-major task to an output tile within one peer shard."""
    blockCoordM = firstBlockM + blockIdx // tilesN
    blockCoordN = blockIdx % tilesN
    actualBlockM = min(tiling.l1_tm, m - blockCoordM * tiling.l1_tm)
    offsetInChunkN = (blockCoordN % tilesPerChunkN) * tiling.l1_tn
    blockOffsetN = blockCoordN // tilesPerChunkN * chunkN + offsetInChunkN
    return blockCoordM, blockOffsetN, actualBlockM, min(tiling.l1_tn, chunkN - offsetInChunkN)


@tla.jit
def block_mmad(
    a_gm,
    b_gm,
    scale_a_gm,
    scale_b_gm,
    output_tile,
    blockCoordM,
    blockOffsetN,
    actualBlockN,
    k_tiles,
    scale_k,
    buffers: MmadBuffers,
    flags: MmadFlags,
    tiling: TilingParams,
):
    """Return one FP32 accumulator ready for FIX writeback to the caller's destination."""
    l1TileM, l1TileN, l1TileK = tiling.l1_tm, tiling.l1_tn, tiling.l1_tk
    acc = tla.make_tensor_like(buffers.l0c, output_tile, tla.arch.L0Clayout)
    tla.wait_flag(flags.result_free)
    tla.set_flag(flags.l1_free)
    tla.set_flag(flags.l0_free)
    for k_tile in tla.range(0, k_tiles, 1):
        tensorBlockA = tla.tile_view(a_gm, tla.make_shape(l1TileM, l1TileK), tla.make_coord(blockCoordM, k_tile))
        tensorBlockB = tla.get_tile(
            b_gm, tla.make_coord(k_tile * l1TileK, blockOffsetN), tla.make_shape(l1TileK, actualBlockN)
        )
        a_l1 = tla.make_tensor_like(buffers.l1a, tensorBlockA, tla.arch.zN)
        b_l1 = tla.make_tensor_like(buffers.l1b, tensorBlockB, tla.arch.nZ)
        tla.wait_flag(flags.l1_free)
        tla.copy(a_l1, tensorBlockA)
        tla.copy(b_l1, tensorBlockB)
        if tla.const_expr(tiling.use_mx):
            sa_l1, sb_l1 = load_mx_scales(
                scale_a_gm,
                scale_b_gm,
                buffers.l1sa,
                buffers.l1sb,
                blockCoordM,
                blockOffsetN,
                k_tile,
                actualBlockN,
                l1TileM,
                scale_k,
            )
        tla.set_flag(flags.l1_ready)
        tla.wait_flag(flags.l1_ready)
        l0_k = tiling.l0_tk
        l0_tiles = (a_l1.origin_shape[1] + l0_k - 1) // l0_k
        for l0_tile in tla.range(0, l0_tiles, 1):
            a_sub = tla.tile_view(a_l1, tla.make_shape(l1TileM, l0_k), tla.make_coord(0, l0_tile))
            b_sub = tla.tile_view(b_l1, tla.make_shape(l0_k, l1TileN), tla.make_coord(l0_tile, 0))
            a_l0 = tla.make_tensor_like(buffers.l0a, a_sub, tla.arch.zN)
            b_l0 = tla.make_tensor_like(buffers.l0b, b_sub, tla.arch.nZ)
            tla.wait_flag(flags.l0_free)
            if tla.const_expr(tiling.use_mx):
                copy_mx_to_l0(a_l0, b_l0, a_sub, b_sub, sa_l1, sb_l1, l1TileM, l1TileN, l0_k, l0_tile)
            else:
                tla.copy(a_l0, a_sub)
                tla.copy(b_l0, b_sub)
            tla.set_flag(flags.l0_ready)
            tla.wait_flag(flags.l0_ready)
            init_c = k_tile == 0 and l0_tile == 0
            if tla.const_expr(tiling.use_mx):
                last = k_tile == k_tiles - 1 and l0_tile == l0_tiles - 1
                tla.mmad_mx(acc, a_l0, b_l0, init_c=init_c, unit_flag=3 if last else 2)
            else:
                tla.mmad(acc, a_l0, b_l0, init_c=init_c)
            tla.set_flag(flags.l0_free)
        tla.set_flag(flags.l1_free)
    tla.wait_flag(flags.l1_free)
    tla.wait_flag(flags.l0_free)
    tla.set_flag(flags.result_ready)
    tla.wait_flag(flags.result_ready)
    return acc
