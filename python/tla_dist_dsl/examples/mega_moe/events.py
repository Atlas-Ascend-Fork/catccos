# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Event groups and initialization for the MegaMoE kernel."""

from __future__ import annotations

from dataclasses import dataclass

from catlass import tla
from catlass import types as tla_types

from examples.mega_moe import (
    activation,
    combine,
    dispatch,
    gmm,
    prepare,
    unpermute,
    weight_prologue,
)
from examples.mega_moe.constants import L1_A_SLOTS, L1_B_SLOTS, L1_SCALE_SLOTS
from examples.mega_moe.layouts import FusedLayout


@dataclass(frozen=True)
class MegamoeEvents:
    vec0: weight_prologue.Vector0Events
    cube_vec0: weight_prologue.CubeVector0Events
    cube: gmm.CubeEvents
    cube_vec1: gmm.CubeVector1Events
    aiv_arrived: tla_types.TlaCrossFlag
    all_aiv: tla_types.TlaCrossFlag
    input_initialized: tla_types.TlaFlag
    pack: prepare.PackEvents
    reset: prepare.ResetEvents
    route: prepare.RouteEvents
    count: prepare.CountEvents
    activation: activation.ActivationEvents
    dispatch: dispatch.DispatchEvents
    combine: combine.CombineEvents
    unpermute: unpermute.UnpermuteRowsEvents | unpermute.UnpermuteColsEvents


@tla.jit
def init_mega_moe_events(_layout: FusedLayout) -> MegamoeEvents:
    # 同一 AIV 上，相同源管线、目标管线和 ID 的事件要等前一阶段消费完信号后才能复用。
    return MegamoeEvents(
        # AIV0 完成 Route 后进入 Prologue，end_prologue 等完剩余的空闲事件后再交给 Unpermute。
        vec0=weight_prologue.Vector0Events(
            # VECTOR -> MTE2 0..2 供行 Unpermute 复用。1 接续 Route，2 接续输入初始化且也供列 Unpermute。
            input_free=(
                tla.flag("w_in_0", tla.pipes.VECTOR, tla.pipes.MTE2, id=0),
                tla.flag("w_in_1", tla.pipes.VECTOR, tla.pipes.MTE2, id=1),
                tla.flag("w_in_2", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
            ),
            # MTE2 -> VECTOR 0..2 供行 Unpermute 复用。1 接续 Route，0 和 2 也供列 Unpermute。
            input_loaded=(
                tla.flag("w_loaded_0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
                tla.flag("w_loaded_1", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
                tla.flag("w_loaded_2", tla.pipes.MTE2, tla.pipes.VECTOR, id=2),
            ),
            # MTE3 -> VECTOR 0..1 接续 Route，其中 0 也供行 Unpermute 写回。
            output_free=(
                tla.flag("w_out_0", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
                tla.flag("w_out_1", tla.pipes.MTE3, tla.pipes.VECTOR, id=1),
            ),
            # VECTOR -> MTE3 0 也供列 Unpermute。
            output_computed=(
                tla.flag("w_computed_0", tla.pipes.VECTOR, tla.pipes.MTE3, id=0),
                tla.flag("w_computed_1", tla.pipes.VECTOR, tla.pipes.MTE3, id=1),
            ),
        ),
        cube_vec0=weight_prologue.CubeVector0Events(
            l1b_free=tuple(tla.cross_flag(f"l1b_free_{slot}", mode=4) for slot in tla.range_constexpr(L1_B_SLOTS)),
            # end_prologue 等完路由 L1B 槽归还后，l1b_ready[0] 用于通知 AIC 可将 L1B 交给共享 GMM2。
            l1b_ready=tuple(tla.cross_flag(f"l1b_ready_{slot}", mode=4) for slot in tla.range_constexpr(L1_B_SLOTS)),
        ),
        # AIC 上的共享 GMM1、路由 GMM 和共享 GMM2 顺序复用这组事件。
        # 每段结束时，end_cube 等完空闲事件，fix_done 等完 FIX 写回。
        cube=gmm.CubeEvents(
            l1a_free=tuple(
                tla.flag(f"l1a_free_{slot}", tla.pipes.MTE1, tla.pipes.MTE2, id=slot)
                for slot in tla.range_constexpr(L1_A_SLOTS)
            ),
            l1s_free=tuple(
                tla.flag(f"l1s_free_{slot}", tla.pipes.MTE1, tla.pipes.MTE2, id=L1_A_SLOTS + slot)
                for slot in tla.range_constexpr(L1_SCALE_SLOTS)
            ),
            l1_loaded=tla.flag("l1_loaded", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
            l0a_free=(
                tla.flag("l0a_free_0", tla.pipes.CUBE, tla.pipes.MTE1, id=0),
                tla.flag("l0a_free_1", tla.pipes.CUBE, tla.pipes.MTE1, id=1),
            ),
            l0b_free=(
                tla.flag("l0b_free_0", tla.pipes.CUBE, tla.pipes.MTE1, id=2),
                tla.flag("l0b_free_1", tla.pipes.CUBE, tla.pipes.MTE1, id=3),
            ),
            l0_loaded=tla.flag("l0_loaded", tla.pipes.MTE1, tla.pipes.CUBE, id=0),
            fix_done=tla.flag("fix_done", tla.pipes.FIX, tla.pipes.SCALAR, id=0),
            # 共享 GMM1 和共享 GMM2 分时复用 MTE1 -> MTE2 的 5..6，各自在 end_cube 中等待归还。
            l1b_free=(
                (
                    tla.flag("shared_direct_b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=L1_A_SLOTS + L1_SCALE_SLOTS),
                    tla.flag(
                        "shared_direct_b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=L1_A_SLOTS + L1_SCALE_SLOTS + 1
                    ),
                )
                if tla.const_expr(_layout.num_shared_experts > 0)
                else None
            ),
        ),
        cube_vec1=gmm.CubeVector1Events(
            gmm1_ready=(tla.cross_flag("gmm1_ready0", mode=4), tla.cross_flag("gmm1_ready1", mode=4)),
            gmm1_free=(tla.cross_flag("gmm1_free0", mode=4), tla.cross_flag("gmm1_free1", mode=4)),
            gmm2_ready=tla.cross_flag("gmm2_ready", mode=4),
            gmm2_free=tla.cross_flag("gmm2_free", mode=4),
        ),
        aiv_arrived=tla.cross_flag("sync_aiv_arrived", mode=2),
        # 输入准备、导出和跨 Rank 握手复用同一跨核事件，每次 sync_aiv 都成对 set/wait。
        all_aiv=tla.cross_flag("sync_all_aiv", mode=0),
        # 初始化结束前等完 VECTOR -> MTE2 2，之后给 AIV0 的 Prologue 或 AIV1 的 Count，最后给 Unpermute。
        input_initialized=tla.flag("input_initialized", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
        # Pack 返回前等完双缓冲事件，Dispatch 复用 MTE2 ↔ MTE3 0..1。
        # Dispatch 结束后，列 Unpermute 再复用 MTE3 -> MTE2 0..1。
        pack=prepare.PackEvents(
            ub_free=(
                tla.flag("pack_free_0", tla.pipes.MTE3, tla.pipes.MTE2, id=0),
                tla.flag("pack_free_1", tla.pipes.MTE3, tla.pipes.MTE2, id=1),
            ),
            ub_loaded=(
                tla.flag("pack_loaded_0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
                tla.flag("pack_loaded_1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
            ),
        ),
        # 两次清零分时复用同一对事件，均在返回前等完。
        # AIV1 的 Count 随后复用 VECTOR -> MTE3 2 和 MTE3 -> SCALAR 2 写回前缀和。
        reset=prepare.ResetEvents(
            zeros_prepared=tla.flag("zeros_prepared", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
            reset_done=tla.flag("reset_done", tla.pipes.MTE3, tla.pipes.SCALAR, id=2),
        ),
        route=prepare.RouteEvents(
            # MTE3 -> VECTOR 0..1 在 Route 返回前等完，之后供 AIV0 的 Prologue 使用。
            # AIV1 的 Activation 复用 0，行 Unpermute 在两个 AIV 上都复用 0。
            buffer_free=(
                tla.flag("route_buffer_free0", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
                tla.flag("route_buffer_free1", tla.pipes.MTE3, tla.pipes.VECTOR, id=1),
                tla.flag("route_buffer_free2", tla.pipes.MTE3, tla.pipes.VECTOR, id=2),
                tla.flag("route_buffer_free3", tla.pipes.MTE3, tla.pipes.VECTOR, id=3),
                tla.flag("route_buffer_free4", tla.pipes.MTE3, tla.pipes.VECTOR, id=4),
                tla.flag("route_buffer_free5", tla.pipes.MTE3, tla.pipes.VECTOR, id=5),
            ),
            # VECTOR ↔ MTE2 1 供 AIV0 的 Prologue 和行 Unpermute 接续使用。
            topk_ids_free=tla.flag("route_topk_ids_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=1),
            topk_ids_loaded=tla.flag("route_topk_ids_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
            # VECTOR -> SCALAR 2 在 AIV1 上交给 Count 的 vector_done。
            gather_done=tla.flag("route_gather_done", tla.pipes.VECTOR, tla.pipes.SCALAR, id=2),
            put_ready=tla.flag("route_put_ready", tla.pipes.SCALAR, tla.pipes.MTE3, id=3),
            put_done=tla.flag("route_put_done", tla.pipes.MTE3, tla.pipes.SCALAR, id=3),
        ),
        count=prepare.CountEvents(
            # MTE2 -> VECTOR 2 供两种 Unpermute 分支复用。
            count_loaded=tla.flag("count_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=2),
            # VECTOR -> SCALAR 2 接续 Route 的 gather_done。
            vector_done=tla.flag("vector_done", tla.pipes.VECTOR, tla.pipes.SCALAR, id=2),
            # SCALAR -> VECTOR 2 交给行 Unpermute 的 scalar_ready[2]。
            counts_ready=tla.flag("counts_ready", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
            # 两次 Reset 完成后，复用 VECTOR -> MTE3 2 和 MTE3 -> SCALAR 2。
            prefix_computed=tla.flag("prefix_computed", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
            prefix_written=tla.flag("prefix_written", tla.pipes.MTE3, tla.pipes.SCALAR, id=2),
            # Decode 下复用输入初始化的 VECTOR -> MTE2 2，随后交给 Unpermute。
            snapshot_reusable=tla.flag("count_snapshot_reusable", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
        ),
        # Activation 使用 AIV1 的核内事件槽，Prologue 使用 AIV0 的事件槽。
        # MTE3 -> VECTOR 0 接续 Route。Activation 收尾后，Unpermute 复用对应管线的 0。
        activation=activation.ActivationEvents(
            gm_written=tla.flag("mx_tile_written", tla.pipes.MTE3, tla.pipes.SCALAR, id=6),
            input_free=tla.flag("activation_input_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0),
            loaded=tla.flag("activation_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
            computed=tla.flag("activation_computed", tla.pipes.VECTOR, tla.pipes.MTE3, id=0),
            reusable=tla.flag("mx_tile_reusable", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
        ),
        # MTE2 ↔ MTE3 0..1 接续 Pack。end_dispatch 等完空闲事件后，列 Unpermute 复用 MTE3 -> MTE2 0..1。
        dispatch=dispatch.DispatchEvents(
            ub_loaded=(
                tla.flag("dispatch_ub_loaded0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
                tla.flag("dispatch_ub_loaded1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
                tla.flag("dispatch_ub_loaded2", tla.pipes.MTE2, tla.pipes.MTE3, id=2),
                tla.flag("dispatch_ub_loaded3", tla.pipes.MTE2, tla.pipes.MTE3, id=3),
                tla.flag("dispatch_ub_loaded4", tla.pipes.MTE2, tla.pipes.MTE3, id=4),
                tla.flag("dispatch_ub_loaded5", tla.pipes.MTE2, tla.pipes.MTE3, id=5),
            ),
            ub_free=(
                tla.flag("dispatch_ub_free0", tla.pipes.MTE3, tla.pipes.MTE2, id=0),
                tla.flag("dispatch_ub_free1", tla.pipes.MTE3, tla.pipes.MTE2, id=1),
                tla.flag("dispatch_ub_free2", tla.pipes.MTE3, tla.pipes.MTE2, id=2),
                tla.flag("dispatch_ub_free3", tla.pipes.MTE3, tla.pipes.MTE2, id=3),
                tla.flag("dispatch_ub_free4", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
                tla.flag("dispatch_ub_free5", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
            ),
            gm_written=tla.flag("dispatch_gm_written", tla.pipes.MTE3, tla.pipes.SCALAR, id=7),
        ),
        combine=combine.CombineEvents(
            ub_loaded=(
                tla.flag("combine_ub_loaded0", tla.pipes.MTE2, tla.pipes.MTE3, id=6),
                tla.flag("combine_ub_loaded1", tla.pipes.MTE2, tla.pipes.MTE3, id=7),
            ),
            ub_free=(
                tla.flag("combine_ub_free0", tla.pipes.MTE3, tla.pipes.MTE2, id=6),
                tla.flag("combine_ub_free1", tla.pipes.MTE3, tla.pipes.MTE2, id=7),
            ),
        ),
        # 导出结束且跨 Rank 握手完成后才进入 Unpermute。
        unpermute=(
            unpermute.UnpermuteColsEvents(
                # MTE3 -> MTE2 0..1 接续 Pack 和 Dispatch。
                input_free=(
                    tla.flag("unpermute_slot_free0", tla.pipes.MTE3, tla.pipes.MTE2, id=0),
                    tla.flag("unpermute_slot_free1", tla.pipes.MTE3, tla.pipes.MTE2, id=1),
                ),
                # 两条管线的 0 接续本 AIV 的 Prologue 或 Activation。
                input_loaded=tla.flag("unpermute_tile_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
                output_ready=tla.flag("unpermute_tile_computed", tla.pipes.VECTOR, tla.pipes.MTE3, id=0),
                # VECTOR ↔ MTE2 2 接续输入初始化和本 AIV 的 Prologue 或 Count。
                weights_loaded=tla.flag("unpermute_weights_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=2),
                weights_free=tla.flag("unpermute_weights_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
            )
            if tla.const_expr(_layout.combine.use_col_tiles)
            else unpermute.UnpermuteRowsEvents(
                # input_free 和 input_loaded 的 0、1、2 分别接续 Prologue 或 Activation、Route、Prologue 或 Count。
                input_free=(
                    tla.flag("unpermute_free0", tla.pipes.VECTOR, tla.pipes.MTE2, id=0),
                    tla.flag("unpermute_free1", tla.pipes.VECTOR, tla.pipes.MTE2, id=1),
                    tla.flag("unpermute_free2", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
                    tla.flag("unpermute_free3", tla.pipes.VECTOR, tla.pipes.MTE2, id=3),
                    tla.flag("unpermute_free4", tla.pipes.VECTOR, tla.pipes.MTE2, id=4),
                    tla.flag("unpermute_free5", tla.pipes.VECTOR, tla.pipes.MTE2, id=5),
                ),
                input_loaded=(
                    tla.flag("unpermute_loaded0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
                    tla.flag("unpermute_loaded1", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
                    tla.flag("unpermute_loaded2", tla.pipes.MTE2, tla.pipes.VECTOR, id=2),
                    tla.flag("unpermute_loaded3", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
                    tla.flag("unpermute_loaded4", tla.pipes.MTE2, tla.pipes.VECTOR, id=4),
                    tla.flag("unpermute_loaded5", tla.pipes.MTE2, tla.pipes.VECTOR, id=5),
                ),
                # SCALAR -> VECTOR 2 接续 AIV1 的 Count。
                scalar_ready=(
                    tla.flag("unpermute_scalar0", tla.pipes.SCALAR, tla.pipes.VECTOR, id=0),
                    tla.flag("unpermute_scalar1", tla.pipes.SCALAR, tla.pipes.VECTOR, id=1),
                    tla.flag("unpermute_scalar2", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
                    tla.flag("unpermute_scalar3", tla.pipes.SCALAR, tla.pipes.VECTOR, id=3),
                    tla.flag("unpermute_scalar4", tla.pipes.SCALAR, tla.pipes.VECTOR, id=4),
                    tla.flag("unpermute_scalar5", tla.pipes.SCALAR, tla.pipes.VECTOR, id=5),
                ),
                weights_loaded=tla.flag("unpermute_weights_loaded", tla.pipes.MTE2, tla.pipes.SCALAR, id=0),
                output_ready=tla.flag("unpermute_computed", tla.pipes.VECTOR, tla.pipes.MTE3, id=3),
                # MTE3 -> VECTOR 0 接续 Route 和本 AIV 的 Prologue 或 Activation。
                output_written=tla.flag("unpermute_written", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
            )
        ),
    )
