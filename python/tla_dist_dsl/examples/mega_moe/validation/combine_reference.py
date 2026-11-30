# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""独立 CPU 数值参考与 workspace；不依赖设备 kernel 的运算代码。"""

from examples.mega_moe.constants import (
    BYTE_SENTINEL,
    OUTPUT_SENTINEL,
    SENTINEL,
)
from examples.mega_moe.layouts import CombineLayout, FusedLayout
from examples.mega_moe.validation.dispatch_reference import expert_rows_from_prefix


def quantize_activation(activation):
    """对应 C++ ComputeGroupMaxExp/ComputeMxScale/QuantizeMxFp8Data。

    E4M3 最大指数为 8；以 BF16 exponent 生成 E8M0，BF16 乘 reciprocal，
    模拟 C++ CTRL[60]=0 下 FP32→E4M3 SAT/RINT：溢出饱和至 ±448，NaN 转 0。
    含 NaN/Inf 的组产生 scale=255、reciprocal=NaN，因此量化数据均为 0。
    """
    import torch

    if activation.dtype != torch.bfloat16 or activation.shape[1] % 32:
        raise ValueError("activation must be BF16 [rows, width divisible by 32]")
    values = activation.cpu().contiguous()
    exponent = (values.view(torch.int16).to(torch.int32) & 0x7F80) >> 7
    maximum = exponent.reshape(values.shape[0], values.shape[1] // 32, 32).amax(dim=-1)
    shared = maximum.clamp_min(8) - 8
    encoded = shared.to(torch.uint8)
    encoded[maximum == 0] = 0
    encoded[maximum == 255] = 255
    reciprocal = torch.exp2((127 - shared).float())
    reciprocal[maximum == 0] = 0
    reciprocal[maximum == 255] = float("nan")
    scaled = (values.float() * reciprocal.repeat_interleave(32, dim=1)).bfloat16().float()
    scaled = scaled.nan_to_num(nan=0.0, posinf=448.0, neginf=-448.0).clamp(-448.0, 448.0)
    quantized = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
    return quantized, encoded


def reference_gmm2(data, scales, weights, weight_scales, expert_rows, layout: FusedLayout):
    """独立解码 packed W2 NZ/E2M1 和 E8M0，输出 BF16 第二投影。"""
    import torch

    d, g = layout.dispatch, layout.gmm2
    if len(expert_rows) != g.experts or any(n < 0 for n in expert_rows):
        raise ValueError("expert_rows must contain one nonnegative count per expert")
    raw = weights.cpu().contiguous().view(torch.uint8)[: g.experts, : g.weight_bytes]
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(g.experts, g.k // 32, g.n // 16, 16, 32)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    decoded = lut[codes.long()].permute(0, 1, 4, 2, 3).reshape(g.experts, g.k, g.n)
    sb = weight_scales.cpu()[: g.experts, : g.n * g.scale_groups]
    sb = torch.exp2(sb.reshape(g.experts, g.n, g.scale_groups).float() - 127)
    decoded *= sb.repeat_interleave(32, dim=2).transpose(1, 2)
    # E8M0 255 是 NaN；其余编码（含 0）均为 2^(code-127)。
    sa = torch.exp2(scales.cpu().float() - 127)
    sa[scales.cpu() == 255] = float("nan")
    a = data.cpu().contiguous().view(torch.float8_e4m3fn).float() * sa.repeat_interleave(32, dim=1)
    result = torch.full((d.output_rows, g.n), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    base = 0
    for expert, rows in enumerate(expert_rows):
        result[base : base + rows] = (a[base : base + rows] @ decoded[expert]).bfloat16()
        base += rows
    return result


def reference_send_rows(output, metadata, expanded, begin, count, layout: CombineLayout):
    """模拟一段完整行的回传，将结果写入各来源 rank 的 expanded 缓冲区。"""
    for row in range(begin, begin + count):
        peer, token, slot = metadata[row, :3].tolist()
        expanded[peer][token * layout.topk + slot] = output[row]


def reference_unpermute(expanded, topk_weights, layout: CombineLayout):
    """按 slot 顺序分开执行 FP32 multiply/add；只在最终输出舍入 BF16。"""
    import torch

    values = expanded[: layout.tokens * layout.topk].reshape(layout.tokens, layout.topk, layout.hidden).float()
    result = values[:, 0] * topk_weights[:, 0:1].float()
    for slot in range(1, layout.topk):
        result = result + values[:, slot] * topk_weights[:, slot : slot + 1].float()
    output = torch.full(
        (layout.tokens + 3, layout.hidden),
        OUTPUT_SENTINEL,
        dtype=torch.bfloat16,
    )
    output[: layout.tokens] = result.bfloat16()
    return output


def initial_workspace(layout: FusedLayout):
    import torch

    d, g = layout.dispatch, layout.gmm2
    result = {
        "quant_data": torch.full((d.output_rows, layout.intermediate), BYTE_SENTINEL, dtype=torch.uint8),
        "quant_scales": torch.full((d.output_rows, g.scale_groups), BYTE_SENTINEL, dtype=torch.uint8),
        "gmm2_output": torch.full((d.output_rows, d.hidden), OUTPUT_SENTINEL, dtype=torch.bfloat16),
        "expanded": torch.full(
            (layout.combine.expanded_rows, d.hidden),
            OUTPUT_SENTINEL,
            dtype=torch.bfloat16,
        ),
        "output": torch.full((layout.tokens + 3, d.hidden), OUTPUT_SENTINEL, dtype=torch.bfloat16),
    }
    result["expanded"][: layout.tokens * d.topk].zero_()
    for name in ("quant_ready", "gmm2_ready"):
        ready = torch.full((d.experts_per_rank + 1, d.ready_stride), SENTINEL, dtype=torch.int32)
        ready[: d.experts_per_rank, : d.ready_tiles * d.ready_words] = 0
        result[name] = ready
    return result


def _reference_gmm2_rank(upstream, weights, weight_scales, layout: FusedLayout, workers):
    """计算单 rank 的量化、GMM2 与对应就绪计数；回传由所有 rank 统一编排。"""
    d = layout.dispatch
    rows = expert_rows_from_prefix(upstream["prefix"], layout)
    total = sum(rows)
    data, scales = quantize_activation(upstream["activation"][:total])
    result = initial_workspace(layout)
    result["quant_data"][:total] = data
    result["quant_scales"][:total] = scales
    result["gmm2_output"] = reference_gmm2(
        result["quant_data"],
        result["quant_scales"],
        weights,
        weight_scales,
        rows,
        layout,
    )
    # 每个 N tile 发布一次量化完成计数；GMM2 ready 只写 slice 起点。
    used = 0
    for expert, count in enumerate(rows):
        result["quant_ready"][expert, : ((count + 255) // 256) * d.ready_words : d.ready_words] = (
            layout.gmm1_tiles_per_m
        )
        begin = 0
        while begin < count:
            if used == d.m_groups_per_wave:
                used = 0
            size = min(count - begin, (d.m_groups_per_wave - used) * 256)
            tiles = ((size + 255) // 256) * ((d.hidden + 255) // 256)
            result["gmm2_ready"][expert, begin // 256 * d.ready_words] = min(tiles, workers)
            used += (size + 255) // 256
            begin += size
    result["expert_rows"] = rows
    return result


def reference_gmm2_combine(
    upstream_results,
    weights,
    weight_scales,
    topk_weights,
    layout: FusedLayout,
    workers=3,
):
    """按 rank 顺序返回量化、GMM2、回传和 Unpermute 的完整参考结果。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")
    if any(len(seq) != layout.dispatch.world for seq in (upstream_results, weights, weight_scales, topk_weights)):
        raise ValueError("inputs must cover every rank")
    results = [
        _reference_gmm2_rank(upstream, weight, scale, layout, workers)
        for upstream, weight, scale in zip(upstream_results, weights, weight_scales)
    ]
    expanded = [result["expanded"] for result in results]
    for upstream, result in zip(upstream_results, results):
        reference_send_rows(
            result["gmm2_output"],
            upstream["metadata"],
            expanded,
            0,
            sum(result["expert_rows"]),
            layout.combine,
        )
    for rank, result in enumerate(results):
        result["output"] = reference_unpermute(result["expanded"], topk_weights[rank], layout.combine)
    return results
