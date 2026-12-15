# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""工作区：各 tensor 的形状与初值、必须 SHMEM 对称分配的窗口，以及功能回归用的哨兵重置。"""

from __future__ import annotations

from dataclasses import fields

from math import prod

import torch

from examples.mega_moe.constants import BYTE_SENTINEL, OUTPUT_SENTINEL, SENTINEL
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.protocol import COUNTER_WORD_OFFSET, COUNTER_WORD_STRIDE, sync_words
from examples.mega_moe.shared_experts import SharedExpertTensors, workspace_shapes

# 这五个窗口跨 rank 读写，所有 rank 必须按相同顺序、shape 和 dtype 分配。
SYMMETRIC_NAMES = ("packed", "routes", "route_counts", "expanded", "rank_sync")
KEPT_ACROSS_LAUNCHES = ("route_counts", "rank_sync")
SHARED_NAMES = tuple(field.name for field in fields(SharedExpertTensors))
# 功能回归在每次 launch 前写入的哨兵，用来发现 kernel 对未写区域的意外依赖。
POISON = 17


def _validate_workers(workers: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")


def _dispatch_specs(layout, workers):
    d = layout.dispatch
    ready = (d.experts_per_rank + 1, d.ready_stride), torch.int32, SENTINEL
    return {
        "packed": ((d.capacity, d.record_bytes), torch.uint8, BYTE_SENTINEL),
        "route_counts": (d.count_shape, torch.int32, SENTINEL),
        "expert_counts": ((workers, d.expert_stride), torch.int32, SENTINEL),
        "routes": ((d.route_rows, d.slot_elements), torch.int32, SENTINEL),
        "prefix": ((workers, d.prefix_stride), torch.int32, SENTINEL),
        "count_ready": ((workers, d.ready_words), torch.int32, 0),
        "data": ((d.output_rows, d.hidden), torch.uint8, BYTE_SENTINEL),
        "scales": ((d.output_rows, d.output_scale_bytes), torch.uint8, BYTE_SENTINEL),
        "metadata": ((d.output_rows, 8), torch.int32, SENTINEL),
        "dispatch_ready": ready,
        "gate_up": ((d.output_rows, 2 * layout.intermediate), torch.bfloat16, OUTPUT_SENTINEL),
        "gmm1_ready": ((workers + 1, d.ready_words), torch.int32, SENTINEL),
        "activation": ((d.output_rows, layout.intermediate), torch.bfloat16, OUTPUT_SENTINEL),
        "activation_ready": ready,
    }


def _combine_specs(layout):
    d = layout.dispatch
    ready = (d.experts_per_rank + 1, d.ready_stride), torch.int32, SENTINEL
    return {
        "quant_data": ((d.output_rows, layout.intermediate), torch.uint8, BYTE_SENTINEL),
        "quant_scales": ((d.output_rows, layout.gmm2.scale_groups), torch.uint8, BYTE_SENTINEL),
        "gmm2_output": ((d.output_rows, d.hidden), torch.bfloat16, OUTPUT_SENTINEL),
        "expanded": ((layout.combine.expanded_rows, d.hidden), torch.bfloat16, OUTPUT_SENTINEL),
        "output": ((layout.tokens + 3, d.hidden), torch.bfloat16, OUTPUT_SENTINEL),
        "quant_ready": ready,
        "gmm2_ready": ready,
    }


def _shared_specs(layout):
    if not layout.num_shared_experts:
        return {}
    return {
        f"shared_{name}": (shape, torch.bfloat16 if name in ("gate_up", "result") else torch.uint8, BYTE_SENTINEL)
        for name, shape in workspace_shapes(layout).items()
    }


def workspace_specs(layout: FusedLayout, workers: int) -> dict:
    """Shape, dtype and initial fill value in symmetric allocation order."""
    _validate_workers(workers)
    return {
        **_shared_specs(layout),
        "rank_sync": ((sync_words(workers * 2), 1), torch.int32, 0),
        **_dispatch_specs(layout, workers),
        **_combine_specs(layout),
    }


def initialize_rank_sync(tensor: torch.Tensor, epoch: int = 0x81) -> None:
    """Initialize the rank handshake buffer in place."""
    tensor.zero_()
    # 首次握手先将计数加一，因此不会与清零的 PE 槽混淆。
    tensor[COUNTER_WORD_OFFSET::COUNTER_WORD_STRIDE, 0].fill_(((epoch & 127) - 1) & 127)


def initialize_workspace(tensors, specs, layout, workers, initial_epoch=0x81) -> None:
    """Initialize the supplied buffers in place on their existing device."""
    d = layout.dispatch
    for name, tensor in tensors.items():
        if name == "rank_sync":
            initialize_rank_sync(tensor, initial_epoch)
        else:
            tensor.fill_(specs[name][2])
    if "route_counts" in tensors:
        counts = tensors["route_counts"]
        if d.decode:
            counts[: d.world, : d.experts_per_rank].zero_()
        else:
            counts[: d.experts_per_rank].zero_()
    if "gmm1_ready" in tensors:
        tensors["gmm1_ready"][:workers].zero_()
    for name in ("dispatch_ready", "activation_ready", "quant_ready", "gmm2_ready"):
        if name in tensors:
            tensors[name][: d.experts_per_rank, : d.ready_tiles * d.ready_words].zero_()
    if "expanded" in tensors:
        tensors["expanded"][: layout.tokens * d.topk].zero_()


def _initial_tensors(specs, layout, workers, initial_epoch=0x81):
    tensors = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype, _) in specs.items()}
    initialize_workspace(tensors, specs, layout, workers, initial_epoch)
    return tensors


def dispatch_workspace(layout: FusedLayout, workers: int) -> dict:
    """CPU reference workspace for Dispatch through SwiGLU."""
    _validate_workers(workers)
    return _initial_tensors(_dispatch_specs(layout, workers), layout, workers)


def combine_workspace(layout: FusedLayout, *, include_output: bool = True) -> dict:
    """CPU workspace for quantization through Combine, with an optional Unpermute output."""
    specs = _combine_specs(layout)
    if not include_output:
        del specs["output"]
    return _initial_tensors(specs, layout, layout.aiv_jobs // 2)


def shared_workspace(layout: FusedLayout) -> dict:
    """CPU reference workspace for local shared experts."""
    return _initial_tensors(_shared_specs(layout), layout, layout.aiv_jobs // 2)


def initial_workspace(layout: FusedLayout, workers: int, initial_epoch: int = 0x81) -> dict:
    """Initial CPU workspace for offline checks."""
    return _initial_tensors(workspace_specs(layout, workers), layout, workers, initial_epoch)


def symmetric_bytes(layout: FusedLayout, workers: int) -> int:
    """Minimum payload bytes for the five symmetric windows, without allocating tensors."""
    specs = workspace_specs(layout, workers)
    return sum(prod(shape) * dtype.itemsize for shape, dtype, _ in (specs[name] for name in SYMMETRIC_NAMES))


def poison_sentinels(tensors: dict, layout: FusedLayout, workers: int) -> None:
    """功能回归在每次 launch 前调用：给就绪计数和可能被裁剪的槽写入哨兵。"""
    d = layout.dispatch
    tensors["count_ready"].fill_(POISON)
    tensors["gmm1_ready"][:workers].fill_(POISON)
    for name in ("dispatch_ready", "activation_ready", "quant_ready", "gmm2_ready"):
        tensors[name][: d.experts_per_rank, : d.ready_tiles * d.ready_words].fill_(POISON)
    if d.max_output < layout.world * layout.tokens * min(d.topk, d.experts_per_rank):
        tensors["expanded"][: layout.tokens * d.topk].fill_(POISON)
