# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""所有 rank 的阶段参考入口、一次性 Pack 与按 metadata 回传。"""

import pytest
import torch

from examples.mega_moe.constants import SENTINEL
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import (
    checks,
    combine_reference,
    dispatch_reference,
    reference,
)


def test_issued_counts_follow_wave_slices_and_rotate_across_aic_groups():
    layout = FusedLayout(experts_per_rank=3, m_groups_per_wave=2, aiv_jobs=8)
    issued = dispatch_reference._reference_issued_counts([0, 513, 257], layout, workers=4)
    expected = torch.zeros((5, layout.dispatch.ready_words), dtype=torch.int32)
    expected[:4, :2] = torch.tensor([[4, 3], [4, 3], [4, 4], [3, 3]], dtype=torch.int32)
    expected[-1].fill_(SENTINEL)
    assert torch.equal(issued, expected)


def test_end_to_end_output_checks_both_mixed_error_limits():
    expected = torch.ones(20, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0] = 1.05
    assert checks.check_end_to_end_output(actual, expected) == 0.05
    actual[1] = 1.05
    with pytest.raises(AssertionError, match="2/20 elements"):
        checks.check_end_to_end_output(actual, expected)
    actual[1] = 1
    actual[0] = 2
    with pytest.raises(AssertionError, match="max mixed error=0.5"):
        checks.check_end_to_end_output(actual, expected)


def test_end_to_end_output_near_zero_and_nonfinite():
    expected = torch.zeros(20, dtype=torch.bfloat16)
    actual = torch.full_like(expected, 0.009)
    assert checks.check_end_to_end_output(actual, expected) == 0.0
    actual[0] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        checks.check_end_to_end_output(actual, expected)


def test_exact_transfer_and_unpermute_distinguish_signed_zero():
    positive = torch.zeros(1, 1, dtype=torch.bfloat16)
    negative = -positive
    weights = torch.ones(1, 1)
    with pytest.raises(AssertionError, match="Combine PUT mismatch"):
        checks.check_combine(negative, positive, positive, active_rows=1)
    with pytest.raises(AssertionError, match="Unpermute"):
        checks.check_unpermute({"topk_weights": weights, "output": negative}, positive, weights)


def test_decode_e8m0_covers_subnormal_power_of_two_and_nan():
    codes = torch.tensor([0, 126, 127, 254, 255], dtype=torch.uint8)
    expected = torch.tensor([2.0**-127, 0.5, 1.0, 2.0**127, float("nan")])
    torch.testing.assert_close(dispatch_reference.decode_e8m0(codes), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("second", [False, True])
def test_projection_decodes_only_active_experts_and_propagates_e8m0_nan(second, monkeypatch):
    layout = FusedLayout(world=1, tokens=2, experts_per_rank=3, hidden=64, intermediate=128, max_output=2)
    gmm = layout.gmm2 if second else layout.gmm1
    data = torch.ones(2, gmm.k).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.full((2, gmm.scale_groups), 127, dtype=torch.uint8)
    weights = torch.full((3, gmm.weight_stride), 0x22, dtype=torch.int8)  # 两个 FP4 1.0
    weight_scales = torch.full((3, gmm.weight_scale_stride), 127, dtype=torch.uint8)
    weight_scales[1, 0] = 255
    scales[1, 0] = 255
    rows = [0, 1, 1]
    decoded = []
    decode = dispatch_reference.decode_e8m0

    def record_decode(values):
        if values.ndim == 1:
            decoded.append(values.numel())
        return decode(values)

    monkeypatch.setattr(dispatch_reference, "decode_e8m0", record_decode)
    if second:
        out = combine_reference.reference_gmm2(data, scales, weights, weight_scales, rows, layout)
    else:
        out = dispatch_reference.reference_gmm1(data, scales, weights, weight_scales, rows, gmm)
    assert decoded == [gmm.n * gmm.scale_groups] * 2
    assert torch.isnan(out[0, 0]) and (out[0, 1:] == gmm.k).all()
    assert torch.isnan(out[1]).all()


def test_reference_quantize_mxfp8_saturates_finite_overflow():
    values = torch.zeros((1, 32), dtype=torch.bfloat16)
    values[0, :8] = torch.tensor([500, -500, 464, -464, 508, -508, 448, -448])

    data, scales = combine_reference.reference_quantize_mxfp8(values)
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


def test_reference_quantize_mxfp8_matches_cpp_special_groups_and_signed_zero():
    values = torch.zeros((4, 32), dtype=torch.bfloat16)
    values[0, 0] = float("nan")
    values[1, 0] = float("inf")
    values[2, 0] = -float("inf")
    values[3, 1] = -0.0

    data, scales = combine_reference.reference_quantize_mxfp8(values)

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
        inputs["data_bytes"],
        inputs["scale_bytes"],
        inputs["topk_ids"],
        inputs["weights"],
        inputs["weight_scales"],
        layout,
        workers=5,
        epoch=0xFF,
    )
    assert len(first) == layout.world
    assert [id(value) for value in packed_inputs] == [id(value) for value in inputs["data_bytes"]]
    for rank, result in enumerate(first):
        assert torch.equal(result["packed"][: layout.tokens, : layout.hidden], inputs["data_bytes"][rank])
        assert result["route_counts"].shape == layout.dispatch.count_shape
        assert result["prefix"].shape[0] == 5
        assert sum(result["expert_rows"]) <= layout.max_output

    upstream_results = [{key: result[key] for key in ("activation", "metadata", "expert_rows")} for result in first]
    second = combine_reference.reference_gmm2_combine(
        upstream_results,
        inputs["weight2"],
        inputs["weight_scales2"],
        layout,
        workers=5,
    )
    assert len(second) == layout.world
    for upstream, downstream in zip(first, second):
        assert "output" not in downstream
        assert downstream["expert_rows"] == upstream["expert_rows"]
        for expert, rows in enumerate(downstream["expert_rows"]):
            # I384 每个 M256 行块有三个 gate/up 配对 tile。
            ready = downstream["quant_ready"][
                expert,
                : ((rows + 255) // 256) * layout.dispatch.ready_words : layout.dispatch.ready_words,
            ]
            assert (ready == 3).all()


def test_gmm2_ready_counts_follow_wave_slice_starts():
    layout = FusedLayout(
        world=1,
        experts_per_rank=3,
        topk=2,
        capacity=4,
        hidden=576,
        max_output=514,
        m_groups_per_wave=2,
        intermediate=128,
        tokens=1,
        aiv_jobs=8,
    )
    inputs = reference.make_inputs(layout)
    upstream = {
        "expert_rows": [0, 1, 513],
        "activation": torch.zeros((layout.max_output, layout.intermediate), dtype=torch.bfloat16),
    }
    result = combine_reference._reference_gmm2_rank(
        upstream, inputs["weight2"][0], inputs["weight_scales2"][0], layout, workers=4
    )
    d = layout.dispatch
    ready = result["gmm2_ready"][: d.experts_per_rank, : d.ready_tiles * d.ready_words : d.ready_words]
    expected = torch.zeros_like(ready)
    # Expert 2 uses the last M tile in wave 0 and starts again at M tile 1 in wave 1.
    expected[1, 0] = 3
    expected[2, :2] = torch.tensor([3, 4], dtype=ready.dtype)
    assert torch.equal(ready, expected)


@pytest.mark.parametrize("invalid", [(-1, 0, 0), (2, 0, 0), (0, -1, 0), (0, 2, 0), (0, 0, -1), (0, 0, 2)])
def test_reference_send_rows_rejects_invalid_metadata(invalid):
    layout = FusedLayout(tokens=2).combine
    metadata = torch.tensor([invalid], dtype=torch.int32)
    expanded = [torch.zeros(layout.expanded_rows, layout.hidden) for _ in range(2)]
    with pytest.raises(ValueError, match="invalid Combine metadata"):
        combine_reference.reference_send_rows(torch.ones(1, layout.hidden), metadata, expanded, 0, 1, layout)
    assert not any(buffer.any() for buffer in expanded)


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
    expanded = [
        torch.full((layout.combine.expanded_rows, layout.hidden), -7, dtype=torch.bfloat16) for _ in range(layout.world)
    ]
    expected = [value.clone() for value in expanded]
    expected[0][3] = output[1]
    expected[1][1] = output[2]

    combine_reference.reference_send_rows(output, metadata, expanded, begin=1, count=2, layout=layout.combine)
    for actual, gold in zip(expanded, expected):
        assert torch.equal(actual, gold)
