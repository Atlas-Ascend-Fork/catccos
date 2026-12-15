# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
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


@pytest.mark.parametrize("epoch, previous", [(0x80, 127), (0x89, 8)])
def test_rank_sync_workspace_initializes_counters_in_place(epoch, previous):
    import torch

    from examples.mega_moe import protocol
    from examples.mega_moe.host.workspace import initialize_workspace, workspace_specs

    layout = FusedLayout(aiv_jobs=6)
    workers = layout.aiv_jobs // 2
    specs = workspace_specs(layout, workers)
    shape, dtype, _ = specs["rank_sync"]
    sync = torch.full(shape, -1, dtype=dtype)
    initialize_workspace({"rank_sync": sync}, specs, layout, workers, epoch)
    assert sync.shape == (protocol.sync_words(layout.aiv_jobs), 1)
    assert sync.dtype == torch.int32
    counters = sync[protocol.COUNTER_WORD_OFFSET :: protocol.COUNTER_WORD_STRIDE, 0]
    assert torch.equal(counters, torch.full((layout.aiv_jobs,), previous, dtype=torch.int32))
    assert torch.count_nonzero(sync) == layout.aiv_jobs


@pytest.mark.parametrize("tokens", [256, 257])
def test_world_size_limit_is_the_same_in_decode_and_prefill(tokens):
    with pytest.raises(ValueError, match="world sizes up to 8"):
        FusedLayout(world=9, tokens=tokens)


@pytest.mark.parametrize("world", [1, 2, 3, 4, 8])
def test_decode_and_prefill_share_rank_sync_workspace(world):
    from examples.mega_moe import protocol
    from examples.mega_moe.host.workspace import initial_workspace

    layout = FusedLayout(world=world, tokens=64, capacity=128, max_output=16)
    assert layout.dispatch.count_shape == (world + 1, layout.dispatch.count_rank_stride)
    prefill = replace(layout, tokens=257, capacity=512)
    for mode in (layout, prefill):
        sync = initial_workspace(mode, mode.aiv_jobs // 2)["rank_sync"]
        assert sync.shape == (protocol.sync_words(mode.aiv_jobs), 1)


@pytest.mark.parametrize("capacity,route_bytes,total_bytes", [(4096, 16384, 222400), (12288, 49152, 255168)])
def test_resident_ub_fits_full_activation_tile_for_v4_pro(capacity, route_bytes, total_bytes):
    layout = FusedLayout(
        world=8,
        experts_per_rank=48,
        capacity=capacity,
        tokens=capacity,
        topk=6,
        hidden=7168,
        intermediate=3072,
        aiv_jobs=64,
    )
    d = layout.dispatch
    assert (d.dispatch_buffer_count, d.route_batch_bytes) == (6, route_bytes)
    assert d.copy_offset == 1536 + route_bytes
    assert layout.combine_offset == 131072 + d.copy_offset + 6 * 7392 + 192 + 6 * 32
    assert layout.combine_offset + layout.combine.scratch_bytes == total_bytes <= constants.UB_BYTES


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
    assert (updated.gmm1.tile_n, updated.gmm1.tiles_per_m) == (256, 3)
    assert (updated.gmm2.tile_n, updated.gmm2.tiles_per_m) == (256, 3)
    assert updated.gmm1_tile_n == 128
    assert (updated.combine.tokens, updated.combine.aiv_jobs) == (1025, 10)
    assert (original.gmm1.k, original.combine.hidden) == (64, 64)


def test_stage_layouts_cannot_override_shared_dimensions():
    with pytest.raises(TypeError):
        FusedLayout(gmm2=GmmLayout(5, 128, 64))


@pytest.mark.parametrize("aiv_jobs", [True, 0, -2, 3, 4.0])
def test_fused_layout_requires_positive_even_aiv_jobs(aiv_jobs):
    with pytest.raises(ValueError, match="aiv_jobs"):
        FusedLayout(aiv_jobs=aiv_jobs, num_shared_experts=1)


def test_fused_layout_validates_input_ub_for_its_aiv_jobs():
    options = dict(world=8, experts_per_rank=1100, topk=1, hidden=8192, capacity=16384)
    with pytest.raises(ValueError, match="SendMask buffers do not fit in UB"):
        FusedLayout(**options, aiv_jobs=6)

    config = FusedLayout(**options, aiv_jobs=64).input_config
    assert max(config.base.scratch_bytes, config.extra.scratch_bytes) <= constants.UB_BYTES


@pytest.mark.parametrize("tokens, decode, tile_n", [(256, True, 128), (257, False, 128)])
def test_fused_mode_propagates_to_dispatch(tokens, decode, tile_n):
    layout = FusedLayout(world=8, tokens=tokens, capacity=1024)
    assert layout.decode is layout.dispatch.decode is decode
    assert layout.gmm1_tile_n == tile_n


def test_decode_dispatch_requires_positive_tokens():
    with pytest.raises(ValueError, match="decode dispatch requires positive tokens"):
        DispatchLayout(decode=True)


def test_combine_layout_is_independent_of_prefill_and_dispatch():
    layout = CombineLayout(hidden=64, tokens=17, topk=3, aiv_jobs=6)
    assert layout.scratch_bytes == 2 * 64 * 2
    assert layout.expanded_rows == 54
    assert layout.unpermute_rows.full_job_count == 5
    assert layout.unpermute_rows.full.tokens_per_batch == 3
    assert layout.unpermute_rows.tail.tokens_per_batch == 2


@pytest.mark.parametrize("intermediate", [128, 3072, 131072])
def test_activation_ub_budget_depends_on_tile_not_model_width(intermediate):
    # 大 I 仍逐 tile 处理，不能用整行量化缓冲预算错误地拒绝。
    layout = FusedLayout(hidden=64, intermediate=intermediate)
    assert (layout.activation.tile_rows, layout.activation.tile_columns) == (256, layout.gmm1_tile_n)
    assert layout.activation.scratch_bytes == 131072
    assert layout.activation.quant_scratch_bytes == 103424
    assert layout.activation.scale_bytes == 1024


def test_activation_live_buffers_fit_without_overlap():
    layout = FusedLayout().activation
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
    scratch = make_layout()
    if isinstance(scratch, FusedLayout):
        scratch = scratch.activation
    monkeypatch.setattr(layouts, "UB_BYTES", scratch.scratch_bytes - 1)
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


@pytest.mark.parametrize("hidden,intermediate", [(192, 128), (576, 640)])
def test_packed_weights_follow_k_window_and_n_panel_order(hidden, intermediate):
    import torch

    from examples.mega_moe.host.weights import (
        prepare_gmm1_weights,
        prepare_gmm2_scales,
        prepare_gmm2_weights,
    )

    layout = FusedLayout(world=1, experts_per_rank=2, hidden=hidden, intermediate=intermediate)
    for gmm in (layout.gmm1, layout.gmm2):
        weights = torch.arange((gmm.experts + 1) * gmm.weight_stride, dtype=torch.int32).view(
            gmm.experts + 1, gmm.weight_stride
        )
        scales = torch.arange((gmm.experts + 1) * gmm.weight_scale_stride, dtype=torch.int32).view(
            gmm.experts + 1, gmm.weight_scale_stride
        )
        columns = torch.arange(gmm.n)
        if gmm == layout.gmm1:
            packed, packed_scales = prepare_gmm1_weights(weights, scales, layout)
            columns = columns.reshape(2, -1, 128).transpose(0, 1).reshape(-1)
        else:
            packed = prepare_gmm2_weights(weights, layout)
            packed_scales = prepare_gmm2_scales(scales, layout)
        groups = gmm.scale_groups
        planar = scales[: gmm.experts, : gmm.n * groups].reshape(gmm.experts, gmm.n, groups)
        expected = torch.cat(
            [
                planar[:, columns[n : n + 256], k : k + 2].reshape(gmm.experts, -1)
                for n in range(0, gmm.n, 256)
                for k in range(0, groups, 2)
            ],
            dim=1,
        )
        assert torch.equal(packed_scales[: gmm.experts, : gmm.n * groups], expected)
        assert torch.equal(packed_scales[gmm.experts :], scales[gmm.experts :])
        columns = columns[::16] // 16
        nz = weights[: gmm.experts, : gmm.weight_bytes].reshape(gmm.experts, gmm.k // 32, gmm.n // 16, 256)
        panels = [
            nz[
                :,
                k // 32 : min(k + 512, gmm.k) // 32,
                columns[n // 16 : min(n + 128, tile + 256) // 16],
            ].reshape(gmm.experts, -1)
            for tile in range(0, gmm.n, 256)
            for k in range(0, gmm.k, 512)
            for n in range(tile, min(tile + 256, gmm.n), 128)
        ]
        assert torch.equal(packed[: gmm.experts, : gmm.weight_bytes], torch.cat(panels, dim=1))
        assert torch.equal(packed[:, gmm.weight_bytes :], weights[:, gmm.weight_bytes :])
        assert torch.equal(packed[gmm.experts :], weights[gmm.experts :])
