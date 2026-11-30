# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""阶段布局的独立性、共用配置传播与 packed 权重 ABI。"""

from dataclasses import replace

import pytest

from examples.mega_moe import constants, layouts
from examples.mega_moe.layouts import (
    ActivationLayout,
    CombineLayout,
    DispatchLayout,
    FusedLayout,
    GmmLayout,
)


def test_shared_updates_rebuild_all_stage_layouts():
    original = FusedLayout(hidden=64, intermediate=128)
    updated = replace(
        original,
        world=1,
        experts_per_rank=6,
        topk=3,
        capacity=1028,
        hidden=576,
        intermediate=384,
        tokens=1025,
        aiv_jobs=10,
    )
    assert isinstance(updated.dispatch, DispatchLayout)
    assert isinstance(updated.combine, CombineLayout)
    assert isinstance(updated.activation, ActivationLayout)
    assert (updated.dispatch.world, updated.dispatch.experts_per_rank) == (1, 6)
    assert (updated.dispatch.hidden, updated.combine.hidden) == (576, 576)
    assert (updated.dispatch.topk, updated.combine.topk) == (3, 3)
    assert (updated.gmm1.experts, updated.gmm2.experts) == (6, 6)
    assert (updated.gmm1.k, updated.gmm1.n) == (576, 768)
    assert (updated.gmm2.k, updated.gmm2.n) == (384, 576)
    assert (updated.combine.tokens, updated.combine.aiv_jobs) == (1025, 10)
    assert (original.gmm1.k, original.combine.hidden) == (64, 64)


def test_stage_layouts_cannot_override_shared_dimensions():
    with pytest.raises(TypeError):
        FusedLayout(gmm2=GmmLayout(5, 128, 64))


@pytest.mark.parametrize("tokens, decode, tile_n", [(256, True, 128), (257, False, 256)])
def test_fused_mode_propagates_to_dispatch(tokens, decode, tile_n):
    layout = FusedLayout(world=8, tokens=tokens, capacity=1024)
    assert layout.decode is layout.dispatch.decode is decode
    assert layout.gmm1_tile_n == tile_n


def test_decode_dispatch_requires_positive_tokens():
    with pytest.raises(ValueError, match="decode dispatch requires positive tokens"):
        DispatchLayout(decode=True)


def test_combine_layout_is_independent_of_prefill_and_dispatch():
    layout = CombineLayout(hidden=64, tokens=17, topk=3, aiv_jobs=6)
    assert layout.expanded_rows == 54
    assert layout.unpermute.full_job_count == 5
    assert layout.unpermute.full.tokens_per_batch == 3
    assert layout.unpermute.tail.tokens_per_batch == 2


@pytest.mark.parametrize("intermediate", [128, 3072, 131072])
def test_activation_ub_budget_depends_on_tile_not_model_width(intermediate):
    # 大 I 仍逐 tile 处理，不能用整行量化缓冲预算错误地拒绝。
    layout = FusedLayout(hidden=64, intermediate=intermediate)
    assert layout.activation.scratch_bytes == 262144
    assert layout.activation.quant_scratch_bytes == 206848
    assert layout.activation.scale_bytes == 2048


def test_activation_live_buffers_fit_without_overlap():
    layout = ActivationLayout()
    gate = (0, layout.input_bytes)
    phases = (
        (
            layout.scratch_bytes,
            [
                gate,
                (
                    layout.up_offset,
                    layout.up_offset + layout.input_bytes,
                ),
            ],
        ),
        (
            layout.quant_scratch_bytes,
            [
                gate,
                (
                    layout.quant_offset,
                    layout.quant_offset + layout.tile_elements,
                ),
                (
                    layout.scale_offset,
                    layout.scale_offset + layout.scale_bytes,
                ),
                (
                    layout.max_exp_offset,
                    layout.max_exp_offset + 2 * layout.scale_groups,
                ),
                (
                    layout.reciprocal_offset,
                    layout.reciprocal_offset + 2 * layout.scale_groups,
                ),
            ],
        ),
    )
    for required_bytes, regions in phases:
        previous_end = 0
        for begin, end in sorted(regions):
            assert previous_end <= begin < end <= required_bytes
            previous_end = end
        assert previous_end == required_bytes <= constants.UB_BYTES
    assert layout.up_offset == layout.quant_offset


@pytest.mark.parametrize("make_layout", [ActivationLayout, FusedLayout])
def test_activation_tile_budget_is_checked(monkeypatch, make_layout):
    monkeypatch.setattr(layouts, "UB_BYTES", ActivationLayout().scratch_bytes - 1)
    with pytest.raises(ValueError, match="activation tile buffers"):
        make_layout()


@pytest.mark.parametrize(
    "second,k,n,weight_stride,scale_groups,scale_stride",
    [
        (False, 576, 768, 221440, 18, 14080),
        (True, 384, 576, 110848, 12, 7168),
    ],
)
def test_projection_layout_preserves_weight_abi(second, k, n, weight_stride, scale_groups, scale_stride):
    layout = FusedLayout(
        hidden=576,
        intermediate=384,
    )
    projection = layout.gmm2 if second else layout.gmm1
    assert isinstance(projection, GmmLayout)
    assert (projection.k, projection.n) == (k, n)
    assert projection.weight_stride == weight_stride
    assert projection.scale_groups == scale_groups
    assert projection.weight_scale_stride == scale_stride


def test_gmm2_supports_hidden_smaller_than_gmm1_output_alignment():
    layout = FusedLayout(
        hidden=64,
        intermediate=128,
    )
    assert (layout.gmm2.k, layout.gmm2.n) == (128, 64)
    assert (layout.gmm2.weight_stride, layout.gmm2.weight_scale_stride) == (4352, 512)


@pytest.mark.parametrize("intermediate", [True, 0, -128, 64, 128.0])
def test_fused_layout_retains_gmm1_intermediate_constraints(intermediate):
    with pytest.raises(ValueError, match="intermediate"):
        FusedLayout(intermediate=intermediate)


def test_fused_layout_retains_gmm1_hidden_alignment():
    with pytest.raises(ValueError, match="hidden must be divisible by 64"):
        FusedLayout(hidden=32)


def test_fused_layout_retains_wave_budget_limit():
    with pytest.raises(ValueError, match="wave budget"):
        FusedLayout(m_groups_per_wave=1 << 22)


@pytest.mark.parametrize(
    "experts,k,n",
    [
        (0, 128, 64),
        (True, 128, 64),
        (3, True, 64),
        (3, 128, False),
        (3, 32, 64),
        (3, 128, 32),
        (3, 65536, 65536),
    ],
)
def test_projection_rejects_invalid_dimensions_and_packed_size(experts, k, n):
    with pytest.raises(ValueError):
        GmmLayout(experts, k, n)
