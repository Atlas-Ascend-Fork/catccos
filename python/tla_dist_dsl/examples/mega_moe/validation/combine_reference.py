# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""独立 CPU 数值参考与 workspace；不依赖设备 kernel 的运算代码。"""

from examples.mega_moe.constants import GMM_TILE_M, OUTPUT_SENTINEL
from examples.mega_moe.host.workspace import combine_workspace
from examples.mega_moe.layouts import CombineLayout, FusedLayout, ceil_div
from examples.mega_moe.validation.dispatch_reference import reference_projection, wave_plan


def reference_quantize_mxfp8(activation):
    """将 BF16 输入量化为 MXFP8 数据和 E8M0 scale。

    对应 C++ ComputeGroupMaxExp/ComputeMxScale/QuantizeMxFp8Data。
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
    return reference_projection(
        data, scales, weights, weight_scales, expert_rows, layout.gmm2, layout.dispatch.output_rows
    )


def reference_send_rows(output, metadata, expanded, begin, count, layout: CombineLayout):
    """模拟一段完整行的回传，将结果写入各来源 rank 的 expanded 缓冲区。"""
    for row in range(begin, begin + count):
        pe, token, slot = metadata[row, :3].tolist()
        if not (0 <= pe < len(expanded) and 0 <= token < layout.tokens and 0 <= slot < layout.topk):
            raise ValueError(f"invalid Combine metadata at row {row}: rank={pe}, token={token}, slot={slot}")
        expanded[pe][token * layout.topk + slot] = output[row]


def reference_unpermute(expanded, topk_weights, layout: CombineLayout, shared_result=None):
    """按 slot 顺序分开执行 FP32 multiply/add；只在最终输出舍入 BF16。"""
    import torch

    values = expanded[: layout.tokens * layout.topk].reshape(layout.tokens, layout.topk, layout.hidden).float()
    result = values[:, 0] * topk_weights[:, 0:1].float()
    for slot in range(1, layout.topk):
        result = result + values[:, slot] * topk_weights[:, slot : slot + 1].float()
    if layout.num_shared_experts:
        for expert in shared_result.reshape(layout.num_shared_experts, layout.tokens, layout.hidden):
            result = result + expert.float()
    output = torch.full(
        (layout.tokens + 3, layout.hidden),
        OUTPUT_SENTINEL,
        dtype=torch.bfloat16,
    )
    output[: layout.tokens] = result.bfloat16()
    return output


def _reference_gmm2_rank(upstream, weights, weight_scales, layout: FusedLayout, workers):
    """计算单 rank 的量化、GMM2 与对应就绪计数；回传由所有 rank 统一编排。"""
    d = layout.dispatch
    rows = upstream["expert_rows"]
    total = sum(rows)
    if not 0 <= total <= d.max_output:
        raise ValueError(f"expert row total {total} is outside [0, {d.max_output}]")
    data, scales = reference_quantize_mxfp8(upstream["activation"][:total])
    result = combine_workspace(layout, include_output=False)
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
    # 每个 N tile 发布一次量化完成计数。
    gmm1_tiles_per_m = layout.gmm1.tiles_per_m
    for expert, count in enumerate(rows):
        end = ceil_div(count, GMM_TILE_M) * d.ready_words
        result["quant_ready"][expert, : end : d.ready_words] = gmm1_tiles_per_m
    # GMM2 ready 只写 slice 起点，计数等于该 slice 参与的 AIC 数。
    gmm2_tiles_per_m = layout.gmm2.tiles_per_m
    for _, expert, begin, count, _ in wave_plan(rows, d.m_groups_per_wave):
        tiles = ceil_div(count, GMM_TILE_M) * gmm2_tiles_per_m
        result["gmm2_ready"][expert, begin // GMM_TILE_M * d.ready_words] = min(tiles, workers)
    result["expert_rows"] = rows
    return result


def reference_gmm2_combine(
    upstream_results,
    weights,
    weight_scales,
    layout: FusedLayout,
    workers=3,
):
    """用各 rank 的激活、有效专家行数和 metadata 计算量化、GMM2 和回传。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")
    if any(len(seq) != layout.world for seq in (upstream_results, weights, weight_scales)):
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
    return results
