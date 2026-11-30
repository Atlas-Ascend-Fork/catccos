# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MegaMoE A8W4：一次 MIX launch 完成输入准备到加权输出。"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from catccos import tla_dist as tla_dist

# isort: split
from catlass import tla

from examples.mega_moe import (
    combine,
    communication,
    compute,
    gmm,
    prepare,
    protocol,
    weight_prologue,
)
from examples.mega_moe.constants import COMPILE_OPTIONS, UB_BYTES  # noqa: F401
from examples.mega_moe.layouts import FusedLayout


@tla.kernel
def mega_moe(
    x_bytes: tla.Tensor,
    scale_bytes: tla.Tensor,
    topk_ids: tla.Tensor,
    packed: tla.Tensor,
    counts: tla.Tensor,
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
    gmm1_ready: tla.Tensor,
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
):
    """AIC/AIV0 按 wave 交错计算，AIV1 独立进行就绪优先级调度。

    x_bytes 为 FP8 E4M3 原始字节，scale_bytes 为 E8M0 scale 输入。packed、routes、
    counts、expanded、rank_sync 必须为 SHMEM 对称分配。首次使用前将
    count 槽和 rank_sync 清零。同一布局重复 launch 时保留 rank_sync 和 count 槽。
    内核自行重置 ready 计数以及裁剪输出时未写入的 expanded 槽。
    block_num 是 AIC group 数，每组对应 AIC、AIV0、AIV1。
    """
    l1_ptr = tla.allocate(512 * 1024, tla.Int8, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(2 * 256 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b_ptr = tla.allocate(2 * 128 * 256, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c_ptr = tla.allocate(256 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_ptr = tla.allocate(UB_BYTES, tla.Int8, tla.AddressSpace.ub, 256)
    # Prologue 结束后事件已排空，与最后的 Unpermute 分时复用 0..3。
    events = weight_prologue.PrologueEvents(
        tla.flag("w_input0", tla.pipes.VECTOR, tla.pipes.MTE2, id=0),
        tla.flag("w_input1", tla.pipes.VECTOR, tla.pipes.MTE2, id=1),
        tla.flag("w_input2", tla.pipes.VECTOR, tla.pipes.MTE2, id=2),
        tla.flag("w_input3", tla.pipes.VECTOR, tla.pipes.MTE2, id=3),
        tla.flag("w_output0", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
        tla.flag("w_output1", tla.pipes.MTE3, tla.pipes.VECTOR, id=1),
        tla.flag("w_output2", tla.pipes.MTE3, tla.pipes.VECTOR, id=2),
        tla.flag("w_output3", tla.pipes.MTE3, tla.pipes.VECTOR, id=3),
        tla.flag("w_loaded0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
        tla.flag("w_loaded1", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        tla.flag("w_loaded2", tla.pipes.MTE2, tla.pipes.VECTOR, id=2),
        tla.flag("w_loaded3", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
        tla.flag("w_computed0", tla.pipes.VECTOR, tla.pipes.MTE3, id=0),
        tla.flag("w_computed1", tla.pipes.VECTOR, tla.pipes.MTE3, id=1),
        tla.flag("w_computed2", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
        tla.flag("w_computed3", tla.pipes.VECTOR, tla.pipes.MTE3, id=3),
        tla.cross_flag("b_free0", mode=4),
        tla.cross_flag("b_free1", mode=4),
        tla.cross_flag("b_ready0", mode=4),
        tla.cross_flag("b_ready1", mode=4),
    )
    cube = gmm.CubeEvents(
        tla.flag("a_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        tla.flag("a_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        tla.flag("scale_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        tla.flag("scale_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        tla.flag("a_scale_loaded", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        tla.flag("l0_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=0),
        tla.flag("l0_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=1),
        tla.flag("l0_loaded", tla.pipes.MTE1, tla.pipes.CUBE, id=0),
        tla.flag("written", tla.pipes.FIX, tla.pipes.SCALAR, id=0),
    )
    arrived = tla.cross_flag("sync_aiv_arrived", mode=2)
    all_aic = tla.cross_flag("sync_all_aic", mode=0)
    release = tla.cross_flag("sync_aiv_release", mode=2)
    all_aiv = tla.cross_flag("sync_all_aiv", mode=0)

    with tla.vector():
        # 让 FP8 量化和 BF16 转换分别使用各自指令的饱和模式。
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
        config = _layout.input_buffers
        if job < config.extra_jobs:
            prepare.initialize_input_scratch(ub_ptr, config.extra, "extra")
            prepare.pack_tokens(
                x_bytes,
                scale_bytes,
                packed_bytes,
                ub_ptr + config.extra.pack_offset,
                job,
                workers * 2,
                _layout.dispatch.pack,
                "extra",
            )
            protocol.reset_ready(
                count_ready,
                dispatch_ready,
                gmm1_ready,
                activation_ready,
                quant_ready,
                gmm2_ready,
                expanded,
                ub_ptr,
                job,
                workers * 2,
                _layout,
                config.extra,
                "extra",
            )
        else:
            prepare.initialize_input_scratch(ub_ptr, config.base, "base")
            prepare.pack_tokens(
                x_bytes,
                scale_bytes,
                packed_bytes,
                ub_ptr + config.base.pack_offset,
                job,
                workers * 2,
                _layout.dispatch.pack,
                "base",
            )
            protocol.reset_ready(
                count_ready,
                dispatch_ready,
                gmm1_ready,
                activation_ready,
                quant_ready,
                gmm2_ready,
                expanded,
                ub_ptr,
                job,
                workers * 2,
                _layout,
                config.base,
                "base",
            )
        if tla.const_expr(_layout.decode):
            # A peer can consume our counts immediately. Pack and any reset of
            # the symmetric Combine receive rows must finish before publication.
            protocol.sync_aiv(all_aiv)
        if job < config.extra_jobs:
            prepare.publish_routes(
                topk_ids,
                routes,
                counts,
                rank,
                epoch,
                ub_ptr,
                job,
                workers * 2,
                _layout.dispatch,
                config.extra,
                "extra",
            )
        else:
            prepare.publish_routes(
                topk_ids,
                routes,
                counts,
                rank,
                epoch,
                ub_ptr,
                job,
                workers * 2,
                _layout.dispatch,
                config.base,
                "base",
            )
        if tla.const_expr(_layout.decode):
            protocol.advance_input_epoch(rank_sync, job)
        protocol.sync_mixed_aiv(arrived, release)
        if tla.const_expr(not _layout.decode):
            protocol.rank_handshake(rank_sync, rank, job, workers * 2, _layout.dispatch.world, all_aiv)
        if tla.arch.sub_block_idx() == 1:
            epoch_word = tla.arch.load_bypass_dcache(rank_sync.ptr_with_coord + protocol.COUNTER_WORD_OFFSET)
            prepare.prepare_count_prefix(
                counts,
                prefix,
                expert_counts,
                count_ready,
                worker,
                (epoch_word & 127) | 128,
                ub_ptr,
                _layout.dispatch,
            )
    with tla.cube():
        protocol.sync_mixed_aic(arrived, all_aic, release)
        worker, workers = tla.arch.block_idx(), tla.arch.block_num()
        ready_ptr = count_ready.ptr_with_coord + worker * _layout.dispatch.ready_words
        ready = tla.arch.load_bypass_dcache(ready_ptr)
        while ready != 1:
            protocol.poll_backoff()
            ready = tla.arch.load_bypass_dcache(ready_ptr)
        compute.run_waves(
            data,
            scales,
            weights,
            weight_scales,
            gate_up,
            dispatch_ready,
            gmm1_ready,
            quant_data,
            quant_scales,
            weight2,
            weight_scales2,
            gmm2_output,
            quant_ready,
            gmm2_ready,
            prefix,
            ub_ptr,
            l1_ptr,
            l0a_ptr,
            l0b_ptr,
            l0c_ptr,
            events,
            cube,
            worker,
            workers,
            False,
            _layout,
        )
    with tla.vector():
        worker, workers = tla.arch.block_idx(), tla.arch.block_num()
        ready_ptr = count_ready.ptr_with_coord + worker * _layout.dispatch.ready_words
        ready = tla.arch.load_bypass_dcache(ready_ptr)
        while ready != 1:
            protocol.poll_backoff()
            ready = tla.arch.load_bypass_dcache(ready_ptr)
        if tla.arch.sub_block_idx() == 0:
            compute.run_waves(
                data,
                scales,
                weights,
                weight_scales,
                gate_up,
                dispatch_ready,
                gmm1_ready,
                quant_data,
                quant_scales,
                weight2,
                weight_scales2,
                gmm2_output,
                quant_ready,
                gmm2_ready,
                prefix,
                ub_ptr,
                l1_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
                events,
                cube,
                worker,
                workers,
                True,
                _layout,
            )
        else:
            communication.run_priority(
                packed,
                routes,
                prefix,
                data,
                scales,
                metadata,
                dispatch_ready,
                gate_up,
                gmm1_ready,
                activation,
                activation_ready,
                quant_data,
                quant_scales,
                quant_ready,
                gmm2_output,
                gmm2_ready,
                expanded,
                ub_ptr,
                rank,
                worker,
                workers,
                _layout,
            )
        # 等所有 AIV 完成导出，再逐 peer 握手；握手结束时再次本地同步。
        protocol.sync_aiv(all_aiv)
        protocol.rank_handshake(
            rank_sync,
            rank,
            worker * 2 + tla.arch.sub_block_idx(),
            workers * 2,
            _layout.dispatch.world,
            all_aiv,
        )
        combine.unpermute(
            expanded,
            topk_weights,
            output,
            ub_ptr,
            worker * 2 + tla.arch.sub_block_idx(),
            workers * 2,
            _layout.combine,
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
    "x_bytes",
    "scale_bytes",
    "topk_ids",
    "packed",
    "counts",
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


def _fake_args(layout=None, workers=3, epoch=0x80):
    from examples.mega_moe.validation import backend as downstream
    from examples.mega_moe.validation import frontend as upstream

    layout = replace(layout or FusedLayout(), aiv_jobs=workers * 2)
    upstream._validate_launch(workers, epoch)
    first = dict(zip(upstream.TENSOR_NAMES, upstream._fake_args(layout, workers, epoch)))
    second = dict(zip(downstream.TENSOR_NAMES, downstream._fake_args(layout, workers)))
    first.update({name: second[name] for name in _EXTRA_NAMES if name in second})
    first["weight2"] = second["weights"]
    first["weight_scales2"] = second["weight_scales"]
    first["rank_sync"] = tla.make_fake_tensor(
        tla.Int32,
        (protocol.sync_words(layout.aiv_jobs), 1),
        (1, 1),
        origin_shape=(protocol.sync_words(layout.aiv_jobs), 1),
        coord=(0, 0),
        layout_tag=tla.arch.RowMajor,
    ).mark_layout_dynamic()
    return (
        *(first[name] for name in TENSOR_NAMES),
        tla.Int32(0),
        layout,
    )


def dump_tlair(layout=None, workers=3, epoch=0x80):
    return mega_moe.dump_mlir(type_args=_fake_args(layout, workers, epoch))


def main():
    from examples.mega_moe.validation.runner import main as run_main

    return run_main()


if __name__ == "__main__":
    raise SystemExit(main())
