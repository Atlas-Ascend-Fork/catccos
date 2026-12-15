# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""完整 MoE 的 CPU 参考；设备运行仅使用原始输入和权重。"""

from examples.mega_moe.constants import SHARED_GMM1_DONE_WORD, SHARED_GMM2_DONE_WORD
from examples.mega_moe.host.weights import prepare_nz_weights
from examples.mega_moe.host.workspace import initial_workspace as initial_workspace
from examples.mega_moe.validation import combine_reference as downstream
from examples.mega_moe.validation import dispatch_reference
from examples.mega_moe.validation.dispatch_reference import wave_plan as wave_plan


DEFAULT_SEED = 20260922


def make_inputs(layout, iteration=0, seed=DEFAULT_SEED, pattern="balanced", ranks=None):
    """Match DeepEP benchmark.inputs and reference.make_weights for each rank.

    ``ranks`` 限定要生成的 rank；各 rank 的随机流相互独立，只生成部分 rank 时结果不变。
    """
    import numpy as np
    import torch

    d = layout.dispatch
    bs = layout.tokens
    ranks = range(d.world) if ranks is None else ranks
    seed += iteration
    data_bytes, scale_bytes = [], []
    topk_ids, topk_weights = [], []
    w1, s1 = [], []
    w2, s2 = [], []
    for rank in ranks:
        rng = np.random.default_rng(seed + rank * 1009 + bs)
        x = rng.normal(0, 0.2, (bs, d.hidden)).astype(np.float32)
        # The activation quantizer uses the same MX rules on these finite BF16 inputs.
        data, scales = downstream.reference_quantize_mxfp8(torch.from_numpy(x).bfloat16())
        data_bytes.append(data)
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
            packed, packed_scales = prepare_nz_weights(data, scales, gmm)
            weights.append(packed)
            weight_scales.append(packed_scales)
    inputs = {
        "data_bytes": data_bytes,
        "scale_bytes": scale_bytes,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "weights": w1,
        "weight_scales": s1,
        "weight2": w2,
        "weight_scales2": s2,
    }
    if layout.num_shared_experts:
        rng = np.random.default_rng(seed + 100000)
        for layer, gmm in enumerate((layout.gmm1, layout.gmm2), start=1):
            shape = (layout.num_shared_experts, gmm.n, gmm.k)
            w = torch.from_numpy(rng.uniform(-6, 6, shape).astype(np.float32)).to(torch.float8_e4m3fn)
            exponent = int(np.floor(-0.5 * np.log2(gmm.k))) - 2
            scales = rng.integers(127 + exponent - 1, 127 + exponent + 2, (*shape[:2], gmm.k // 64, 2), dtype=np.uint8)
            inputs[f"shared_l{layer}"] = (w, torch.from_numpy(scales))
    return inputs


def shared_result(inputs, rank, layout):
    """用原始平面权重独立计算本地每个 token 的每个共享专家输出。"""
    import torch

    def decode(data, scales):
        scale = dispatch_reference.decode_e8m0(scales)
        return data.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(32, dim=-1)

    x = decode(inputs["data_bytes"][rank], inputs["scale_bytes"][rank])
    outputs = []
    for expert in range(layout.num_shared_experts):
        layers = []
        for weight, scales in (inputs["shared_l1"], inputs["shared_l2"]):
            layers.append(decode(weight[expert], scales[expert].flatten(1)))
        gate_up = (x @ layers[0].T).bfloat16()
        activated = dispatch_reference.reference_swiglu(gate_up, layout.clamp_limit)
        quant = decode(*downstream.reference_quantize_mxfp8(activated))
        outputs.append((quant @ layers[1].T).bfloat16())
    return torch.cat(outputs)


def reference_all(inputs, layout, workers=3, epoch=0x80):
    """按 rank 返回从 Pack 到 Unpermute 的完整 MoE 参考结果。"""
    first = dispatch_reference.reference_dispatch_gmm1_swiglu(
        inputs["data_bytes"],
        inputs["scale_bytes"],
        inputs["topk_ids"],
        inputs["weights"],
        inputs["weight_scales"],
        layout,
        workers,
        epoch,
    )
    if layout.num_shared_experts:
        for rank, result in enumerate(first):
            result["count_ready"][0, SHARED_GMM1_DONE_WORD : SHARED_GMM2_DONE_WORD + 1] = workers
            result["shared_result"] = shared_result(inputs, rank, layout)
    topk_weights = inputs["topk_weights"]
    if len(topk_weights) != layout.world:
        raise ValueError("inputs must cover every rank")
    second = downstream.reference_gmm2_combine(
        first,
        inputs["weight2"],
        inputs["weight_scales2"],
        layout,
        workers,
    )
    combine = layout.combine
    results = []
    for rank, (upstream, combined) in enumerate(zip(first, second)):
        output = downstream.reference_unpermute(
            combined["expanded"], topk_weights[rank], combine, upstream.get("shared_result")
        )
        results.append({**upstream, **combined, "output": output})
    return results


def compute_order(expert_rows, budget, tokens):
    """C++ AIC/AIV0 顺序，包含 B>=512 的一波延后与收尾。"""
    waves = sorted({s[0] for s in wave_plan(expert_rows, budget)})
    order = []
    for wave in waves:
        order.append(("gmm1", wave))
        if tokens < 512:
            order.append(("gmm2", wave))
        elif wave > 0:
            order.append(("gmm2", wave - 1))
    if tokens >= 512 and waves:
        order.append(("gmm2", waves[-1]))
    return order
