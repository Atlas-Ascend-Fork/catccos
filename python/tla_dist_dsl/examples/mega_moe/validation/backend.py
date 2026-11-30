# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""后半段编译参数与 CPU 结果校验。"""

from catlass import tla

from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import combine_reference as reference

TENSOR_NAMES = (
    "activation",
    "activation_ready",
    "prefix",
    "count_ready",
    "metadata",
    "dispatch_ready",
    "weights",
    "weight_scales",
    "topk_weights",
    "quant_data",
    "quant_scales",
    "quant_ready",
    "gmm2_output",
    "gmm2_ready",
    "expanded",
    "output",
)


def validate_workers(workers):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")


def _fake_args(layout: FusedLayout, workers=3):
    validate_workers(workers)
    d, g = layout.dispatch, layout.gmm2

    def tensor(dtype, rows, cols):
        return tla.make_fake_tensor(
            dtype,
            (rows, cols),
            (cols, 1),
            origin_shape=(rows, cols),
            coord=(0, 0),
            layout_tag=tla.arch.RowMajor,
        ).mark_layout_dynamic()

    return (
        tensor(tla.BFloat16, d.output_rows, layout.intermediate),
        tensor(tla.Int32, d.experts_per_rank + 1, d.ready_stride),
        tensor(tla.Int32, workers, d.prefix_stride),
        tensor(tla.Int32, workers, d.ready_words),
        tensor(tla.Int32, d.output_rows, 8),
        tensor(tla.Int32, d.experts_per_rank + 1, d.ready_stride),
        tensor(tla.Int8, g.experts + 1, g.weight_stride),
        tensor(tla.UInt8, g.experts + 1, g.weight_scale_stride),
        tensor(tla.Float32, layout.tokens, d.topk),
        tensor(tla.UInt8, d.output_rows, layout.intermediate),
        tensor(tla.UInt8, d.output_rows, g.scale_groups),
        tensor(tla.Int32, d.experts_per_rank + 1, d.ready_stride),
        tensor(tla.BFloat16, d.output_rows, d.hidden),
        tensor(tla.Int32, d.experts_per_rank + 1, d.ready_stride),
        tensor(tla.BFloat16, layout.combine.expanded_rows, d.hidden),
        tensor(tla.BFloat16, layout.tokens + 3, d.hidden),
        layout,
    )


def check_outputs(actual, gold, inputs, layout):
    import torch

    total = sum(gold["expert_rows"])
    for name in ("quant_data", "quant_scales", "quant_ready", "gmm2_ready"):
        if not torch.equal(actual[name], gold[name]):
            indices = (actual[name] != gold[name]).nonzero()[:8]
            differences = [
                (
                    index.tolist(),
                    actual[name][tuple(index)].item(),
                    gold[name][tuple(index)].item(),
                )
                for index in indices
            ]
            raise AssertionError(f"{name} or sentinel mismatch (index, actual, expected): {differences}")
    for name, expected in inputs.items():
        if not torch.equal(actual[name], expected):
            raise AssertionError(f"input {name} changed")
    torch.testing.assert_close(actual["gmm2_output"][:total], gold["gmm2_output"][:total], rtol=0.016, atol=0.5)
    if not torch.equal(actual["gmm2_output"][total:], gold["gmm2_output"][total:]):
        raise AssertionError("GMM2 sentinel overwritten")
    # 写回区与远端实际 GMM2 结果另做逐位检查；这里检查独立 CPU GEMM 参考。
    active = layout.tokens * layout.dispatch.topk
    torch.testing.assert_close(actual["expanded"][:active], gold["expanded"][:active], rtol=0.016, atol=0.5)
    if not torch.equal(actual["expanded"][active:], gold["expanded"][active:]):
        raise AssertionError("expanded sentinel overwritten")
    # Unpermute 的参考使用实际接收值，严格检查 FP32 槽顺序及 BF16 舍入。
    expected = reference.reference_unpermute(actual["expanded"], inputs["topk_weights"], layout.combine)
    if not torch.equal(actual["output"], expected):
        raise AssertionError("weighted Unpermute or sentinel mismatch")
