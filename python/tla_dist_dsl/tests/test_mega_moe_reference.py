# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""所有 rank 的阶段参考入口、一次性 Pack 与按 metadata 回传。"""

import pytest
import torch

from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import combine_reference, dispatch_reference, reference


def test_end_to_end_output_checks_both_mixed_error_limits():
    expected = torch.ones(20, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0] = 1.05
    reference.check_end_to_end_output(actual, expected)  # Exactly 5% may exceed 0.01.
    actual[1] = 1.05
    with pytest.raises(AssertionError, match="2/20 elements"):
        reference.check_end_to_end_output(actual, expected)
    actual[1] = 1
    actual[0] = 2
    with pytest.raises(AssertionError, match="max mixed error=0.5"):
        reference.check_end_to_end_output(actual, expected)


def test_end_to_end_output_near_zero_and_nonfinite():
    expected = torch.zeros(20, dtype=torch.bfloat16)
    actual = torch.full_like(expected, 0.009)
    reference.check_end_to_end_output(actual, expected)
    actual[0] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        reference.check_end_to_end_output(actual, expected)


def test_quantize_activation_saturates_finite_overflow():
    values = torch.zeros((1, 32), dtype=torch.bfloat16)
    values[0, :8] = torch.tensor([500, -500, 464, -464, 508, -508, 448, -448])

    data, scales = combine_reference.quantize_activation(values)
    decoded = data.view(torch.float8_e4m3fn).float()

    assert scales.tolist() == [[127]]
    assert torch.isfinite(decoded).all()
    torch.testing.assert_close(
        decoded[0, :8],
        torch.tensor([448, -448] * 4, dtype=torch.float32),
        rtol=0,
        atol=0,
    )
    assert (decoded[0, 8:] == 0).all()


def test_quantize_activation_matches_cpp_special_groups_and_signed_zero():
    values = torch.zeros((4, 32), dtype=torch.bfloat16)
    values[0, 0] = float("nan")
    values[1, 0] = float("inf")
    values[2, 0] = -float("inf")
    values[3, 1] = -0.0

    data, scales = combine_reference.quantize_activation(values)

    assert scales[:, 0].tolist() == [255, 255, 255, 0]
    assert (data[:3] == 0).all()
    expected_zero = torch.zeros(32, dtype=torch.uint8)
    expected_zero[1] = 0x80
    assert torch.equal(data[3], expected_zero)


def test_complete_reference_keeps_finite_inputs_finite():
    layout = FusedLayout(
        world=2,
        experts_per_rank=3,
        topk=2,
        capacity=516,
        hidden=576,
        max_output=2052,
        m_groups_per_wave=4,
        intermediate=384,
        tokens=513,
        aiv_jobs=6,
        debug_intermediates=True,
    )
    inputs = reference.make_inputs(layout, seed=2026)
    results = reference.reference_all(inputs, layout, workers=3, epoch=0x81)

    for result in results:
        for name in ("gate_up", "activation", "gmm2_output", "expanded", "output"):
            assert torch.isfinite(result[name]).all(), name
        rows = sum(result["expert_rows"])
        quantized = result["quant_data"][:rows].contiguous().view(torch.float8_e4m3fn)
        assert torch.isfinite(quantized.float()).all()


def test_reference_uses_local_weights_for_gmm1():
    layout = FusedLayout(
        world=2,
        experts_per_rank=2,
        topk=2,
        capacity=11,
        hidden=64,
        max_output=32,
        m_groups_per_wave=2,
        intermediate=128,
        tokens=8,
    )
    inputs = reference.make_inputs(layout)
    assert inputs["topk_ids"][0][:2].tolist() == [[0, 2], [1, 3]]
    assert not torch.equal(inputs["weights"][0], inputs["weights"][1])
    inputs["weights"][0][: layout.gmm1.experts, : layout.gmm1.weight_bytes].zero_()

    rank0, rank1 = reference.reference_all(inputs, layout)
    for result, has_nonzero in ((rank0, False), (rank1, True)):
        rows = sum(result["expert_rows"])
        assert rows > 0
        assert bool(result["gate_up"][:rows].any()) == has_nonzero


def test_stage_entries_cover_all_ranks_and_pack_each_input_once(monkeypatch):
    layout = FusedLayout(
        world=3,
        experts_per_rank=3,
        topk=2,
        capacity=260,
        hidden=64,
        max_output=300,
        m_groups_per_wave=2,
        intermediate=384,
        tokens=257,
    )
    inputs = reference.make_inputs(layout)
    packed_inputs = []
    pack = dispatch_reference.reference_pack

    def record_pack(x, scales, config, capacity):
        packed_inputs.append(x)
        return pack(x, scales, config, capacity)

    monkeypatch.setattr(dispatch_reference, "reference_pack", record_pack)
    first = dispatch_reference.reference_dispatch_gmm1_swiglu(
        inputs["x_bytes"],
        inputs["scale_bytes"],
        inputs["topk_ids"],
        inputs["weights"],
        inputs["weight_scales"],
        layout,
        workers=5,
        epoch=0xFF,
    )
    assert len(first) == layout.world
    assert [id(value) for value in packed_inputs] == [id(value) for value in inputs["x_bytes"]]
    for rank, result in enumerate(first):
        assert torch.equal(result["packed"][: layout.tokens, : layout.hidden], inputs["x_bytes"][rank])
        assert result["prefix"].shape[0] == 5
        assert sum(result["expert_rows"]) <= layout.max_output

    second = combine_reference.reference_gmm2_combine(
        first,
        inputs["weight2"],
        inputs["weight_scales2"],
        inputs["topk_weights"],
        layout,
        workers=5,
    )
    assert len(second) == layout.world
    for upstream, downstream in zip(first, second):
        assert downstream["expert_rows"] == upstream["expert_rows"]
        for expert, rows in enumerate(downstream["expert_rows"]):
            # I384 每个 M256 行块有两个 N tile，独立后半段入口也应返回完整计数。
            ready = downstream["quant_ready"][
                expert,
                : ((rows + 255) // 256) * layout.dispatch.ready_words : layout.dispatch.ready_words,
            ]
            assert (ready == 2).all()


def test_reference_send_rows_respects_range_rank_and_topk_slot():
    layout = FusedLayout(
        world=2,
        experts_per_rank=3,
        topk=2,
        capacity=260,
        hidden=64,
        intermediate=128,
        tokens=257,
    )
    output = torch.arange(4 * layout.hidden).reshape(4, layout.hidden).bfloat16()
    metadata = torch.tensor([[1, 2, 0], [0, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=torch.int32)
    expanded_shape = (layout.combine.expanded_rows, layout.hidden)
    expanded = [torch.full(expanded_shape, -7, dtype=torch.bfloat16) for _ in range(layout.world)]
    expected = [value.clone() for value in expanded]
    expected[0][3] = output[1]
    expected[1][1] = output[2]

    combine_reference.reference_send_rows(output, metadata, expanded, begin=1, count=2, layout=layout.combine)
    for actual, gold in zip(expanded, expected):
        assert torch.equal(actual, gold)
