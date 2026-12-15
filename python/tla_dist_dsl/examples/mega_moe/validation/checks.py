# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MegaMoE 设备结果、输入缓冲区和哨兵的逐阶段校验。"""


def _check_exact(name, actual, expected):
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: got {actual.shape} {actual.dtype}, expected {expected.shape} {expected.dtype}")
    if actual.dtype == torch.bfloat16:
        # BF16 的正负零在浮点比较中相等，回传和归并必须保留符号位。
        actual, expected = actual.view(torch.int16), expected.view(torch.int16)
    if torch.equal(actual, expected):
        return
    # 大权重矩阵发生错误时避免一次性生成全部差异位置。
    index = torch.unravel_index((actual != expected).byte().argmax(), actual.shape)
    index = tuple(i.item() for i in index)
    raise AssertionError(
        f"{name} mismatch at {index}: actual={actual[index].item()}, expected={expected[index].item()}"
    )


def check_pack(actual, gold, inputs, layout):
    """校验打包后的有效载荷、容量哨兵和原始数据。"""
    d = layout.dispatch
    # DataCopyPad(false) 的记录 padding 无数值语义；与 C++ 一样只约束有效载荷。
    _check_exact(
        "packed FP8 data",
        actual["packed"][: layout.tokens, : d.hidden],
        gold["packed"][: layout.tokens, : d.hidden],
    )
    _check_exact(
        "packed scale",
        actual["packed"][: layout.tokens, d.data_bytes : d.data_bytes + d.scale_bytes],
        gold["packed"][: layout.tokens, d.data_bytes : d.data_bytes + d.scale_bytes],
    )
    _check_exact("packed capacity sentinel", actual["packed"][layout.tokens :], gold["packed"][layout.tokens :])
    for name, expected in inputs.items():
        _check_exact(f"input {name}", actual[name], expected)


def check_routes(actual, gold, topk_ids):
    """精确比较路由索引、带 epoch 的路由计数和原始 top-k 索引。"""
    for name in ("route_counts", "routes"):
        _check_exact(name, actual[name], gold[name])
    _check_exact("input topk_ids", actual["topk_ids"], topk_ids)


def check_count_prefix(actual, gold):
    """精确比较有效专家行数、前缀和与计数就绪标记。"""
    for name in ("expert_counts", "prefix", "count_ready"):
        _check_exact(name, actual[name], gold[name])


def check_dispatch(actual, gold):
    """精确比较 Dispatch 搬运后的数据、尺度、元数据和就绪计数。"""
    total = sum(gold["expert_rows"])
    for name in ("data", "scales"):
        _check_exact(name, actual[name], gold[name])
    _check_exact("dispatch_ready", actual["dispatch_ready"], gold["ready"])
    _check_exact("metadata", actual["metadata"][:total, :3], gold["metadata"][:total, :3])
    _check_exact("metadata sentinel", actual["metadata"][total:], gold["metadata"][total:])


def check_gmm1(actual, gold, inputs):
    """校验 GMM1 输出、提交计数、权重和保护区。"""
    import torch

    total = sum(gold["expert_rows"])
    _check_exact("gmm1_ready", actual["gmm1_ready"], gold["gmm1_ready"])
    for name, expected in inputs.items():
        _check_exact(f"input {name}", actual[name], expected)
    torch.testing.assert_close(actual["gate_up"][:total], gold["gate_up"][:total], rtol=0.016, atol=0.5)
    _check_exact("gate_up sentinel", actual["gate_up"][total:], gold["gate_up"][total:])


def check_swiglu(actual, gold, expected):
    """校验 BF16 SwiGLU 输出、就绪计数和保护区。"""
    import torch

    total = expected.shape[0]
    _check_exact("activation_ready", actual["activation_ready"], gold["activation_ready"])
    torch.testing.assert_close(actual["activation"][:total], expected, rtol=0.008, atol=0.0078125)
    _check_exact("activation sentinel", actual["activation"][total:], gold["activation"][total:])


def check_mxfp8_quant(actual, gold):
    """精确比较 MXFP8 数据、尺度和量化就绪计数。"""
    for name in ("quant_data", "quant_scales", "quant_ready"):
        _check_exact(name, actual[name], gold[name])


def check_gmm2(actual, gold, inputs):
    """校验 GMM2 输出、就绪计数、权重和保护区。"""
    import torch

    total = sum(gold["expert_rows"])
    _check_exact("gmm2_ready", actual["gmm2_ready"], gold["gmm2_ready"])
    for name, expected in inputs.items():
        _check_exact(f"input {name}", actual[name], expected)
    torch.testing.assert_close(actual["gmm2_output"][:total], gold["gmm2_output"][:total], rtol=0.016, atol=0.5)
    _check_exact("GMM2 sentinel", actual["gmm2_output"][total:], gold["gmm2_output"][total:])


def check_combine(actual, cpu_expected, transfer_expected, active_rows):
    """按容差比较 CPU 回传参考，并逐位检查实际 GMM2 输出的回传。"""
    import torch

    torch.testing.assert_close(actual[:active_rows], cpu_expected[:active_rows], rtol=0.016, atol=0.5)
    _check_exact("expanded sentinel", actual[active_rows:], cpu_expected[active_rows:])
    _check_exact("Combine PUT", actual, transfer_expected)


def check_unpermute(actual, expected, topk_weights):
    """精确比较加权归并结果、路由权重和输出哨兵。"""
    _check_exact("input topk_weights", actual["topk_weights"], topk_weights)
    _check_exact("weighted Unpermute or sentinel", actual["output"], expected)


def check_end_to_end_output(actual, expected) -> float:
    """按 DeepEP MegaMoE golden.compare 校验输出并返回混合误差超差比例。"""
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
    total = mixed.numel()
    largest = mixed.max().item()
    if bad > 0.05 * total or largest > 0.1:
        worst = tuple(i.item() for i in torch.unravel_index(mixed.argmax(), mixed.shape))
        raise AssertionError(
            f"end-to-end output vs CPU golden: {bad}/{total} elements exceed {threshold:g} "
            f"(allowed 5%), max mixed error={largest:.6g} (limit 0.1), "
            f"index={worst}, actual={actual[worst].item():g}, expected={expected[worst].item():g}, "
            f"max absolute error={absolute.max().item():.6g}"
        )
    return bad / total
