# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""本地共享专家的原生 MXFP8 投影与 SwiGLU。"""

from dataclasses import dataclass

import catccos  # noqa: F401

# isort: split
from catlass import tla

from examples.mega_moe import gmm, protocol
from examples.mega_moe.constants import GMM_TILE_M
from examples.mega_moe.layouts import FusedLayout


@dataclass(frozen=True)
class SharedExpertTensors:
    weight1: tla.Tensor
    scale1: tla.Tensor
    weight2: tla.Tensor
    scale2: tla.Tensor
    gate_up: tla.Tensor
    quant_data: tla.Tensor
    quant_scales: tla.Tensor
    result: tla.Tensor


def workspace_shapes(layout):
    rows = layout.num_shared_experts * layout.tokens
    return {
        "gate_up": (rows, 2 * layout.intermediate),
        "quant_data": (rows, layout.intermediate),
        "quant_scales": (rows, layout.intermediate // 32),
        "result": (rows, layout.hidden),
    }


@tla.jit
def wait_stage_complete(ready, word: tla.Constexpr[int], workers):
    while tla.arch.load_bypass_dcache(ready.ptr_with_coord + word) != workers:
        protocol.poll_backoff()


@tla.jit
def run_projection(
    shared: SharedExpertTensors,
    data: tla.Tensor,
    scales: tla.Tensor,
    l1: tla.Pointer,
    l0a: tla.Pointer,
    l0b: tla.Pointer,
    l0c: tla.Pointer,
    cube_events: gmm.CubeEvents,
    _layout: FusedLayout,
    second: tla.Constexpr[bool],
):
    if tla.const_expr(second):
        config = _layout.gmm2
        weights, scale, output = shared.weight2, shared.scale2, shared.result
        tile_n = 224 if tla.const_expr(_layout.decode) else config.tile_n
    else:
        config = _layout.gmm1
        weights, scale, output = shared.weight1, shared.scale1, shared.gate_up
        tile_n = 192 if tla.const_expr(_layout.decode) else config.tile_n
    m_tiles = (_layout.tokens + GMM_TILE_M - 1) // GMM_TILE_M
    n_tiles = (config.n + tile_n - 1) // tile_n
    cube_slots = (tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0))
    gmm.begin_cube(cube_events, None)
    for tile in tla.range(tla.arch.block_idx(), _layout.num_shared_experts * m_tiles * n_tiles, tla.arch.block_num()):
        expert = tile // (m_tiles * n_tiles)
        token = (tile // n_tiles % m_tiles) * GMM_TILE_M
        column = tile % n_tiles * tile_n
        rows, cols = min(GMM_TILE_M, _layout.tokens - token), min(tile_n, config.n - column)
        output_row = expert * _layout.tokens + token
        input_row = output_row if tla.const_expr(second) else token
        gm_b = tla.make_tensor(
            tla.recast_ptr(
                weights.ptr + expert.to(tla.Int64) * tla.Int64(config.n * config.k),
                dtype=tla.Float8E4M3FN,
            ),
            tla.make_layout_with_tag((config.k, config.n), tla.Float8E4M3FN, tla.arch.nZ),
        )
        cube_slots = gmm.compute_projection(
            data,
            gm_b,
            scales,
            scale,
            output,
            l1,
            l0a,
            l0b,
            l0c,
            expert,
            input_row,
            output_row,
            column,
            rows,
            cols,
            cube_slots,
            None,
            cube_events,
            config,
        )
    gmm.end_cube(cube_events, None)
    tla.set_flag(cube_events.fix_done)
    tla.wait_flag(cube_events.fix_done)
