# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MegaMoE A8W4：一次 MIX launch 完成输入准备到加权输出。"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from catccos import tla_dist as tla_dist

# isort: split
from catlass import tla

from examples.mega_moe import (
    communication,
    compute,
    events as moe_events,
    prepare,
    protocol,
    schedule,
    shared_experts,
    unpermute,
)
from examples.mega_moe.constants import (  # noqa: F401
    COMPILE_OPTIONS,
    GMM2_ISSUED_WORD,
    L0_STAGE_BYTES,
    L1_BYTES,
    SHARED_ACTIVATION_DONE_WORD,
    SHARED_GMM1_DONE_WORD,
    SHARED_GMM2_DONE_WORD,
    UB_BYTES,
)
from examples.mega_moe.layouts import FusedLayout


@tla.kernel
def mega_moe(
    data_bytes: tla.Tensor,
    scale_bytes: tla.Tensor,
    topk_ids: tla.Tensor,
    packed: tla.Tensor,
    route_counts: tla.Tensor,
    expert_counts: tla.Tensor,
    routes: tla.Tensor,
    prefix: tla.Tensor,
    count_ready: tla.Tensor,
    data: tla.Tensor,
    scales: tla.Tensor,
    metadata: tla.Tensor,
    dispatch_ready: tla.Tensor,
    weights: tla.Tensor,
    weight_scales: tla.Tensor,
    gate_up: tla.Tensor,
    gmm_issued_counts: tla.Tensor,
    activation: tla.Tensor,
    activation_ready: tla.Tensor,
    weight2: tla.Tensor,
    weight_scales2: tla.Tensor,
    topk_weights: tla.Tensor,
    quant_data: tla.Tensor,
    quant_scales: tla.Tensor,
    quant_ready: tla.Tensor,
    gmm2_output: tla.Tensor,
    gmm2_ready: tla.Tensor,
    expanded: tla.Tensor,
    output: tla.Tensor,
    rank_sync: tla.Tensor,
    rank: tla.Int32,
    _layout: FusedLayout,
    shared_tensors: shared_experts.SharedExpertTensors | None,
):
    """AIC/AIV0 按 wave 协作，AIV1 按就绪优先级调度。

    张量按 TENSOR_NAMES 传入，启动前调用 host.launcher.validate_launch_inputs。
    gmm_issued_counts 对应工作区键 gmm1_ready。
    topk_ids 为按 token、slot 展平的连续 Int32 张量。data_bytes 和 scale_bytes
    分别存放 FP8 E4M3 和 E8M0 的 UInt8 字节。禁用共享专家时传入 shared_tensors=None。

    packed、routes、route_counts、expanded 和 rank_sync 使用 SHMEM 对称分配。
    首次启动前清零 route_counts 的有效槽，用 host.workspace.initialize_rank_sync 初始化
    rank_sync。同一布局连续启动时复用这两个缓冲区。每个 block 含一个 AIC 和两个 AIV。
    """
    events = moe_events.init_mega_moe_events(_layout)
    l1_ptr = tla.allocate(L1_BYTES, tla.Int8, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(2 * L0_STAGE_BYTES, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b_ptr = tla.allocate(2 * L0_STAGE_BYTES, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c_ptr = tla.allocate(256 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_ptr = tla.allocate(UB_BYTES, tla.Int8, tla.AddressSpace.ub, 256)

    if tla.const_expr(_layout.num_shared_experts > 0):
        with tla.cube():
            shared_experts.run_projection(
                shared_tensors,
                data_bytes,
                scale_bytes,
                l1_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
                events.cube,
                _layout,
                second=False,
            )
    with tla.vector():
        # 量化和 BF16 转换各用指令指定的饱和模式。
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        worker, workers = tla.arch.block_idx(), tla.arch.block_num()
        job = worker * 2 + tla.arch.sub_block_idx()
        epoch = protocol.input_epoch(rank_sync, job)
        packed_bytes = tla.make_tensor(
            tla.recast_ptr(packed.ptr, dtype=tla.UInt8),
            tla.make_layout(
                tla.make_shape(_layout.dispatch.capacity, _layout.dispatch.record_bytes),
                tla.make_stride(_layout.dispatch.record_bytes, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        input_layout = (
            _layout.input_config.extra if job < _layout.input_config.extra_jobs else _layout.input_config.base
        )
        prepare.initialize_input_scratch(ub_ptr, input_layout, events.input_initialized)
        prepare.pack_tokens(
            data_bytes,
            scale_bytes,
            packed_bytes,
            ub_ptr + input_layout.pack_offset,
            job,
            workers * 2,
            events.pack,
            _layout.dispatch.pack,
        )
        prepare.reset_expanded_rows(
            expanded,
            ub_ptr,
            job,
            workers * 2,
            events.reset,
            _layout,
            input_layout,
        )
        prepare.publish_routes(
            topk_ids,
            routes,
            route_counts,
            ub_ptr,
            rank,
            epoch,
            job,
            workers * 2,
            events.route,
            _layout.dispatch,
            input_layout,
        )
        prepare.reset_ready_counters(
            count_ready,
            dispatch_ready,
            gmm_issued_counts,
            activation_ready,
            quant_ready,
            gmm2_ready,
            ub_ptr,
            job,
            workers * 2,
            events.reset,
            _layout,
            input_layout,
        )
        # 同步输入准备和计数器重置，再通知 AIC。
        protocol.sync_aiv(events.all_aiv)
        tla.cross_core_set_flag(events.aiv_arrived, tla.pipes.MTE3)
        protocol.rank_handshake(rank_sync, rank, job, workers * 2, _layout.dispatch.world, events.all_aiv)
        if tla.arch.sub_block_idx() == 1:
            epoch_count = tla.arch.load_bypass_dcache(rank_sync.ptr_with_coord + protocol.COUNTER_WORD_OFFSET)
            prepare.prepare_count_prefix(
                route_counts,
                prefix,
                expert_counts,
                count_ready,
                ub_ptr + _layout.activation.scratch_bytes,
                worker,
                (epoch_count & 127) | 128,
                events.count,
                _layout.dispatch,
            )
    with tla.cube():
        tla.cross_core_wait_flag(events.aiv_arrived, tla.pipes.SCALAR)
        if tla.const_expr(_layout.num_shared_experts > 0):
            # 计数器重置后再登记共享 GMM1 完成。
            tla.arch.atomic_add(count_ready.ptr + SHARED_GMM1_DONE_WORD, 1)
        worker, workers = tla.arch.block_idx(), tla.arch.block_num()
        ready_ptr = count_ready.ptr_with_coord + worker * _layout.dispatch.ready_words
        ready = tla.arch.load_bypass_dcache(ready_ptr)
        while ready != 1:
            protocol.poll_backoff()
            ready = tla.arch.load_bypass_dcache(ready_ptr)
        schedule.refresh_expert_counts(expert_counts, worker, _layout.experts_per_rank)
        compute.run_waves(
            data,
            scales,
            weights,
            weight_scales,
            gate_up,
            dispatch_ready,
            gmm_issued_counts,
            quant_data,
            quant_scales,
            weight2,
            weight_scales2,
            gmm2_output,
            quant_ready,
            expert_counts,
            ub_ptr,
            l1_ptr,
            l0a_ptr,
            l0b_ptr,
            l0c_ptr,
            worker,
            workers,
            events.cube,
            None,
            events.cube_vec0,
            events.cube_vec1,
            _layout,
            producer=False,
        )
        if tla.const_expr(_layout.num_shared_experts > 0):
            # 等待 AIV0 释放 L1 权重槽。
            tla.cross_core_wait_flag(events.cube_vec0.l1b_ready[0], tla.pipes.SCALAR, aiv_id=0)
            shared_experts.wait_stage_complete(count_ready, SHARED_ACTIVATION_DONE_WORD, workers)
            shared_experts.run_projection(
                shared_tensors,
                shared_tensors.quant_data,
                shared_tensors.quant_scales,
                l1_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
                events.cube,
                _layout,
                second=True,
            )
            tla.arch.atomic_add(count_ready.ptr + SHARED_GMM2_DONE_WORD, 1)
    with tla.vector():
        worker, workers = tla.arch.block_idx(), tla.arch.block_num()
        ready_ptr = count_ready.ptr_with_coord + worker * _layout.dispatch.ready_words
        ready = tla.arch.load_bypass_dcache(ready_ptr)
        while ready != 1:
            protocol.poll_backoff()
            ready = tla.arch.load_bypass_dcache(ready_ptr)
        schedule.refresh_expert_counts(expert_counts, worker, _layout.experts_per_rank)
        if tla.arch.sub_block_idx() == 0:
            compute.run_waves(
                data,
                scales,
                weights,
                weight_scales,
                gate_up,
                dispatch_ready,
                gmm_issued_counts,
                quant_data,
                quant_scales,
                weight2,
                weight_scales2,
                gmm2_output,
                quant_ready,
                expert_counts,
                ub_ptr,
                l1_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
                worker,
                workers,
                events.cube,
                events.vec0,
                events.cube_vec0,
                events.cube_vec1,
                _layout,
                producer=True,
            )
            if tla.const_expr(_layout.num_shared_experts > 0):
                tla.cross_core_set_flag(events.cube_vec0.l1b_ready[0], tla.pipes.MTE3, aiv_id=0)
        else:
            gmm2_issued_counts = tla.make_tensor(
                gmm_issued_counts.ptr_with_coord + GMM2_ISSUED_WORD,
                tla.make_layout(
                    tla.make_shape(workers, 1),
                    tla.make_stride(_layout.dispatch.ready_words, 1),
                ),
            )
            communication.run_aiv1_priority(
                packed,
                routes,
                expert_counts,
                data,
                scales,
                metadata,
                dispatch_ready,
                gate_up,
                gmm_issued_counts,
                activation,
                activation_ready,
                quant_data,
                quant_scales,
                quant_ready,
                gmm2_output,
                gmm2_issued_counts,
                gmm2_ready,
                expanded,
                ub_ptr,
                rank,
                worker,
                workers,
                events.cube_vec1,
                act_events=events.activation,
                dispatch_events=events.dispatch,
                combine_events=events.combine,
                _layout=_layout,
                shared_tensors=shared_tensors,
                shared_done_count=count_ready,
            )
        # 所有 AIV 完成 Combine 写回后再跨 rank 握手。
        protocol.sync_aiv(events.all_aiv)
        protocol.rank_handshake(
            rank_sync,
            rank,
            worker * 2 + tla.arch.sub_block_idx(),
            workers * 2,
            _layout.dispatch.world,
            events.all_aiv,
        )
        shared_output = None
        if tla.const_expr(_layout.num_shared_experts > 0):
            shared_experts.wait_stage_complete(count_ready, SHARED_GMM2_DONE_WORD, workers)
            shared_output = shared_tensors.result
        unpermute.unpermute(
            expanded,
            topk_weights,
            output,
            ub_ptr,
            worker * 2 + tla.arch.sub_block_idx(),
            workers * 2,
            events.unpermute,
            _layout.combine,
            shared_output,
        )


_EXTRA_NAMES = (
    "weight2",
    "weight_scales2",
    "topk_weights",
    "quant_data",
    "quant_scales",
    "quant_ready",
    "gmm2_output",
    "gmm2_ready",
    "expanded",
    "output",
    "rank_sync",
)
TENSOR_NAMES = (
    "data_bytes",
    "scale_bytes",
    "topk_ids",
    "packed",
    "route_counts",
    "expert_counts",
    "routes",
    "prefix",
    "count_ready",
    "data",
    "scales",
    "metadata",
    "dispatch_ready",
    "weights",
    "weight_scales",
    "gate_up",
    "gmm1_ready",
    "activation",
    "activation_ready",
) + _EXTRA_NAMES


if __name__ == "__main__":
    from examples.mega_moe.validation.runner import main

    raise SystemExit(main())
