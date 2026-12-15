# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""不初始化 NPU 的离线编译参数：fake tensor 与 TLA IR 导出。"""

from __future__ import annotations

from dataclasses import replace

import catccos  # noqa: F401

# isort: split
from catlass import tla

from examples.mega_moe.host.tensor_utils import fake_tensor, fake_vector
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.protocol import sync_words
from examples.mega_moe.shared_experts import SharedExpertTensors, workspace_shapes


def validate_launch(workers: int, epoch: int) -> None:
    """检查离线编译和功能回归使用的 AIC group 数与握手 epoch。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or not 0x80 <= epoch <= 0xFF:
        raise ValueError("epoch must be an integer in 0x80..0xff")


def _routed_fake_args(layout: FusedLayout, workers: int):
    """按 ``mega_moe.TENSOR_NAMES`` 排列的假 tensor。"""
    d, first, second = layout.dispatch, layout.gmm1, layout.gmm2
    experts = d.experts_per_rank + 1
    return (
        fake_tensor(tla.UInt8, layout.tokens, d.hidden),  # data_bytes
        fake_tensor(tla.UInt8, layout.tokens, d.scale_bytes),  # scale_bytes
        fake_vector(tla.Int32, layout.tokens * d.topk),  # topk_ids
        fake_tensor(tla.Int32, d.capacity, d.record_bytes // 4),  # packed
        fake_tensor(tla.Int32, *d.count_shape),  # route_counts
        fake_tensor(tla.Int32, workers, d.expert_stride),  # expert_counts
        fake_tensor(tla.Int32, d.route_rows, d.slot_elements),  # routes
        fake_tensor(tla.Int32, workers, d.prefix_stride),  # prefix
        fake_tensor(tla.Int32, workers, d.ready_words),  # count_ready
        fake_tensor(tla.UInt8, d.output_rows, d.hidden),  # data
        fake_tensor(tla.UInt8, d.output_rows, d.output_scale_bytes),  # scales
        fake_tensor(tla.Int32, d.output_rows, 8),  # metadata
        fake_tensor(tla.Int32, experts, d.ready_stride),  # dispatch_ready
        fake_tensor(tla.Int8, experts, first.weight_stride),  # weights
        fake_tensor(tla.UInt8, experts, first.weight_scale_stride),  # weight_scales
        fake_tensor(tla.BFloat16, d.output_rows, 2 * layout.intermediate),  # gate_up
        fake_tensor(tla.Int32, workers + 1, d.ready_words),  # gmm1_ready
        fake_tensor(tla.BFloat16, d.output_rows, layout.intermediate),  # activation
        fake_tensor(tla.Int32, experts, d.ready_stride),  # activation_ready
        fake_tensor(tla.Int8, experts, second.weight_stride),  # weight2
        fake_tensor(tla.UInt8, experts, second.weight_scale_stride),  # weight_scales2
        fake_tensor(tla.Float32, layout.tokens, d.topk),  # topk_weights
        fake_tensor(tla.UInt8, d.output_rows, layout.intermediate),  # quant_data
        fake_tensor(tla.UInt8, d.output_rows, second.scale_groups),  # quant_scales
        fake_tensor(tla.Int32, experts, d.ready_stride),  # quant_ready
        fake_tensor(tla.BFloat16, d.output_rows, d.hidden),  # gmm2_output
        fake_tensor(tla.Int32, experts, d.ready_stride),  # gmm2_ready
        fake_tensor(tla.BFloat16, layout.combine.expanded_rows, d.hidden),  # expanded
        fake_tensor(tla.BFloat16, layout.tokens + 3, d.hidden),  # output
        fake_tensor(tla.Int32, sync_words(layout.aiv_jobs), 1),  # rank_sync
    )


def fake_shared_experts(layout: FusedLayout) -> SharedExpertTensors:
    """构造融合 kernel 的共享专家参数。"""
    experts = layout.num_shared_experts
    weights = []
    for n, k in ((2 * layout.intermediate, layout.hidden), (layout.hidden, layout.intermediate)):
        weights.extend((fake_tensor(tla.UInt8, experts, n * k), fake_tensor(tla.UInt8, experts, n * k // 32)))
    workspace = {
        name: fake_tensor(tla.BFloat16 if name in ("gate_up", "result") else tla.UInt8, *shape)
        for name, shape in workspace_shapes(layout).items()
    }
    return SharedExpertTensors(*weights, **workspace)


def fake_args(layout: FusedLayout | None = None, workers: int = 3, epoch: int = 0x80):
    """离线编译用的类型样例：与真实 launch 的参数结构一致。"""
    validate_launch(workers, epoch)
    if layout is None:
        layout = FusedLayout(aiv_jobs=workers * 2)
    else:
        layout = replace(layout, aiv_jobs=workers * 2)
    shared = fake_shared_experts(layout) if layout.num_shared_experts else None
    return (*_routed_fake_args(layout, workers), tla.Int32(0), layout, shared)


def dump_tlair(kernel, layout: FusedLayout | None = None, workers: int = 3, epoch: int = 0x80) -> str:
    """导出 kernel 的 TLA IR，不初始化 NPU。"""
    return kernel.dump_mlir(type_args=fake_args(layout, workers, epoch))
