# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""完整 MoE 的 CPU 参考；设备运行仅使用原始输入和权重。"""

from examples.mega_moe.constants import BYTE_SENTINEL, WEIGHT_SENTINEL
from examples.mega_moe.protocol import initial_sync_tensor
from examples.mega_moe.validation import combine_reference as downstream
from examples.mega_moe.validation import dispatch_reference
from examples.mega_moe.validation import frontend as upstream

DEFAULT_SEED = 20260922


def _pack_weights(data, scales, gmm):
    import torch

    # DeepEP generates [expert, N, K/2]. DSL consumes [expert, K/32, N/16, 16, 16].
    packed = torch.from_numpy(data).reshape(gmm.experts, gmm.n // 16, 16, gmm.k // 32, 16)
    weights = torch.full((gmm.experts + 1, gmm.weight_stride), WEIGHT_SENTINEL, dtype=torch.int8)
    weights[: gmm.experts, : gmm.weight_bytes].reshape(gmm.experts, gmm.k // 32, gmm.n // 16, 16, 16).copy_(
        packed.permute(0, 3, 1, 2, 4).view(torch.int8)
    )
    scale_bytes = torch.full((gmm.experts + 1, gmm.weight_scale_stride), BYTE_SENTINEL, dtype=torch.uint8)
    scale_bytes[: gmm.experts, : gmm.n * gmm.scale_groups] = torch.from_numpy(scales).reshape(gmm.experts, -1)
    return weights, scale_bytes


def make_inputs(layout, iteration=0, seed=DEFAULT_SEED, pattern="balanced"):
    """Match DeepEP benchmark.inputs and reference.make_weights for each rank."""
    import numpy as np
    import torch

    d = layout.dispatch
    bs = layout.tokens
    seed += iteration
    x_bytes, scale_bytes = [], []
    topk_ids, topk_weights = [], []
    w1, s1 = [], []
    w2, s2 = [], []
    for rank in range(d.world):
        rng = np.random.default_rng(seed + rank * 1009 + bs)
        x = rng.normal(0, 0.2, (bs, d.hidden)).astype(np.float32)
        # The activation quantizer uses the same MX rules on these finite BF16 inputs.
        data, scales = downstream.quantize_activation(torch.from_numpy(x).bfloat16())
        x_bytes.append(data)
        scale_bytes.append(scales)
        if pattern == "balanced":
            start = rank * bs * d.topk
            routes = np.arange(start, start + bs * d.topk, dtype=np.int64)
            ids = ((routes % d.world) * d.experts_per_rank + (routes // d.world) % d.experts_per_rank).reshape(
                bs, d.topk
            )
        elif pattern == "random":
            ids = np.array([rng.choice(d.total_experts, d.topk, replace=False) for _ in range(bs)])
        elif pattern == "skewed":
            ids = np.broadcast_to(np.arange(d.topk), (bs, d.topk))
        else:
            raise ValueError(f"Unknown DeepEP routing pattern: {pattern}")
        route_weights = rng.random(ids.shape, dtype=np.float32)
        if pattern == "random":
            route_weights = 2 * route_weights - 1
        route_weights /= np.abs(route_weights).sum(axis=1, keepdims=True)
        topk_ids.append(torch.from_numpy(ids.astype(np.int32)))
        topk_weights.append(torch.from_numpy(route_weights))

        rng = np.random.default_rng(seed + rank)
        for gmm, weights, weight_scales in (
            (layout.gmm1, w1, s1),
            (layout.gmm2, w2, s2),
        ):
            data = rng.integers(0, 256, (gmm.experts, gmm.n, gmm.k // 2), dtype=np.uint8)
            exponent = int(np.floor(-0.5 * np.log2(gmm.k))) - 2
            scales = rng.integers(
                127 + exponent - 1,
                127 + exponent + 2,
                (gmm.experts, gmm.n, gmm.k // 64, 2),
                dtype=np.uint8,
            )
            packed, packed_scales = _pack_weights(data, scales, gmm)
            weights.append(packed)
            weight_scales.append(packed_scales)
    return {
        "x_bytes": x_bytes,
        "scale_bytes": scale_bytes,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "weights": w1,
        "weight_scales": s1,
        "weight2": w2,
        "weight_scales2": s2,
    }


def initial_workspace(layout, workers, initial_epoch=0x81):
    return {
        "rank_sync": initial_sync_tensor(workers * 2, initial_epoch),
        **upstream._initial_workspace(layout, workers),
        **downstream.initial_workspace(layout),
    }


def reference_all(inputs, layout, workers=3, epoch=0x80):
    """串接两个所有 rank 的阶段入口，按 rank 顺序合并完整 MoE 参考结果。"""
    first = dispatch_reference.reference_dispatch_gmm1_swiglu(
        inputs["x_bytes"],
        inputs["scale_bytes"],
        inputs["topk_ids"],
        inputs["weights"],
        inputs["weight_scales"],
        layout,
        workers,
        epoch,
    )
    second = downstream.reference_gmm2_combine(
        first,
        inputs["weight2"],
        inputs["weight_scales2"],
        inputs["topk_weights"],
        layout,
        workers,
    )
    return [{**a, **b} for a, b in zip(first, second)]


def check_end_to_end_output(actual, expected):
    """对有效 token 使用 DeepEP MegaMoE golden.compare 的混合误差规则。"""
    import torch

    if actual.shape != expected.shape:
        raise AssertionError(f"end-to-end output shape {actual.shape} != CPU golden {expected.shape}")
    actual, expected = actual.float(), expected.float()
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        raise AssertionError("non-finite end-to-end output or CPU golden")

    threshold = 0.01
    absolute = (actual - expected).abs()
    scale = torch.maximum(actual.abs(), expected.abs()).clamp_min(2**-14 / threshold) + 1e-9
    mixed = torch.where(absolute < threshold, absolute, absolute / scale)
    bad = (mixed > threshold).sum().item()
    largest = mixed.max().item()
    if bad > 0.05 * mixed.numel() or largest > 0.1:
        worst = tuple(i.item() for i in torch.unravel_index(mixed.argmax(), mixed.shape))
        raise AssertionError(
            f"end-to-end output vs CPU golden: {bad}/{mixed.numel()} elements exceed {threshold} "
            f"(allowed 5%), max mixed error={largest:.6g} (limit 0.1), "
            f"index={worst}, actual={actual[worst].item():g}, expected={expected[worst].item():g}, "
            f"max absolute error={absolute.max().item():.6g}"
        )


def wave_plan(expert_rows, budget):
    """可审阅的 host 调度参考：(wave, expert, begin, rows, global_base)。"""
    if budget <= 0 or any(rows < 0 for rows in expert_rows):
        raise ValueError("budget must be positive and row counts nonnegative")
    used = wave = base = 0
    result = []
    for expert, rows in enumerate(expert_rows):
        begin = 0
        while begin < rows:
            if used == budget:
                used, wave = 0, wave + 1
            count = min(rows - begin, (budget - used) * 256)
            result.append((wave, expert, begin, count, base))
            used += (count + 255) // 256
            begin += count
        base += rows
    return result


def compute_order(expert_rows, budget, tokens):
    """C++ AIC/AIV0 顺序，包含 B>=4096 的一波延后与收尾。"""
    waves = sorted({s[0] for s in wave_plan(expert_rows, budget)})
    order = []
    for wave in waves:
        order.append(("gmm1", wave))
        if tokens < 4096:
            order.append(("gmm2", wave))
        elif wave > 0:
            order.append(("gmm2", wave - 1))
    if tokens >= 4096 and waves:
        order.append(("gmm2", waves[-1]))
    return order
