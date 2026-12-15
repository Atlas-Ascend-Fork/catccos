# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""C++ host 策略逐式校验及独立设备 Unpermute 校验。"""

import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from catlass import tla

import catccos  # noqa: F401
from examples.mega_moe import unpermute
from examples.mega_moe.constants import COMPILE_OPTIONS
from examples.mega_moe.events import init_mega_moe_events
from examples.mega_moe.host.tensor_utils import create_tla_tensor, fake_tensor
from examples.mega_moe.layouts import CombineLayout, FusedLayout
from examples.mega_moe.policy import plan_unpermute_rows_config
from examples.mega_moe.validation.combine_reference import reference_unpermute


@pytest.mark.parametrize(
    "tokens,full_job_count,expected_tail",
    [
        (512, 51, (5, 2, 258112)),  # 尾块处理 2 个 token。
        (560, 56, (0, 0, 0)),  # 56 个 job 全部满载。
        (510, 51, (0, 0, 0)),  # 5 个 job 空闲，仍无尾块。
    ],
)
def test_target_configuration_matches_cpp(tokens, full_job_count, expected_tail):
    plan = plan_unpermute_rows_config(tokens, 7168, 6, 56)
    assert plan.full_job_count == full_job_count
    assert (plan.full.input_buffers, plan.full.tokens_per_batch) == (5, 10)
    assert (plan.tail.input_buffers, plan.tail.tokens_per_batch, plan.tail.scratch_bytes) == expected_tail
    assert plan.full.accumulator_offset == 86016
    assert plan.full.weights_offset == 258048
    assert plan.full.scratch_bytes == 258304


def test_column_plans_preserve_legacy_double_buffer_partition():
    layouts = (
        CombineLayout(hidden=7168, tokens=512, topk=6, aiv_jobs=56, num_shared_experts=1),
        CombineLayout(hidden=128, tokens=13, topk=2, num_shared_experts=1),
        CombineLayout(hidden=128, tokens=257, topk=2, num_shared_experts=8),
    )
    for layout in layouts:
        legacy = layout.unpermute_rows
        columns = layout.unpermute_plan
        assert layout.use_col_tiles
        assert columns == layout.unpermute_cols
        assert columns.full_job_count == legacy.full_job_count
        for row_plan, col_plan in ((legacy.full, columns.full), (legacy.tail, columns.tail)):
            assert col_plan.input_buffers == 2
            assert col_plan.tokens_per_batch == row_plan.tokens_per_batch
            assert col_plan.scratch_bytes == row_plan.scratch_bytes
            if row_plan.tokens_per_batch:
                assert col_plan.weights_offset == row_plan.weights_offset


def test_column_chunk_width_and_fallback_use_each_active_job():
    layout = CombineLayout(hidden=1024, tokens=14, topk=1, aiv_jobs=3, num_shared_experts=8)
    assert layout.use_col_tiles
    assert layout.unpermute_plan.full.chunk_columns == 1024
    assert layout.unpermute_plan.tail.chunk_columns == 768

    layout = CombineLayout(hidden=128, tokens=13, topk=1, aiv_jobs=3, num_shared_experts=8)
    assert layout.unpermute_cols.full.chunk_columns == 128
    assert layout.unpermute_cols.tail.chunk_columns == 0
    assert not layout.use_col_tiles
    assert layout.unpermute_plan == layout.unpermute_rows


def probe_layout(tokens, hidden, topk, workers=3):
    return FusedLayout(
        world=1,
        experts_per_rank=topk,
        topk=topk,
        capacity=tokens,
        hidden=hidden,
        max_output=0,
        tokens=tokens,
        aiv_jobs=workers * 2,
    )


@tla.kernel
def unpermute_probe(
    expanded: tla.Tensor,
    weights: tla.Tensor,
    output: tla.Tensor,
    _layout: FusedLayout,
):
    events = init_mega_moe_events(_layout)
    ub = tla.allocate(262144, tla.Int8, tla.AddressSpace.ub, 256)
    # 与完整算子一样使用每组 AIC+AIV0+AIV1；纯 AIV launch 不是这个 block_num 契约。
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        unpermute.unpermute(
            expanded,
            weights,
            output,
            ub,
            tla.arch.block_idx() * 2 + tla.arch.sub_block_idx(),
            tla.arch.block_num() * 2,
            events.unpermute,
            _layout.combine,
        )


@pytest.mark.parametrize(
    "hidden,topk,event",
    [(64, 3, "unpermute_free0"), (1024, 12, "unpermute_tile_loaded")],
)
def test_host_plan_specializes_unpermute_probe(hidden, topk, event):
    fused_layout = probe_layout(tokens=13, hidden=hidden, topk=topk)
    layout = fused_layout.combine
    args = (
        fake_tensor(tla.BFloat16, layout.expanded_rows, hidden),
        fake_tensor(tla.Float32, layout.tokens, topk),
        fake_tensor(tla.BFloat16, layout.tokens, hidden),
        fused_layout,
    )
    assert event in unpermute_probe.dump_mlir(type_args=args)


def run_probe(device):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(device))
    for tokens, hidden, topk, workers in [
        (257, 64, 1, 3),
        (257, 128, 1, 3),
        (13, 1024, 12, 3),
        (513, 576, 3, 3),
        (512, 7168, 6, 28),
        (25001, 64, 6, 1),
    ]:
        fused_layout = probe_layout(tokens, hidden, topk, workers)
        layout = fused_layout.combine
        generator = torch.Generator().manual_seed(917)
        expanded = (torch.randn((layout.expanded_rows, hidden), generator=generator) * 32).bfloat16()
        weights = torch.randn((tokens, topk), generator=generator)
        # 按位校验首项为负零和正零时的累加结果。
        expanded[:topk, 0] = -0.0
        expanded[:topk, 1] = 0.0
        weights[0] = 1.0
        expected = reference_unpermute(expanded, weights, layout)
        output = torch.full_like(expected, -91).npu()
        args = (
            *[create_tla_tensor(t) for t in (expanded.npu(), weights.npu(), output)],
            fused_layout,
        )
        artifact = tla.compile(
            unpermute_probe,
            *args,
            **COMPILE_OPTIONS,
        )
        artifact(*args, block_num=workers)
        torch.npu.synchronize()
        actual = output.cpu()
        actual_bits = actual.view(torch.int16)
        expected_bits = expected.view(torch.int16)
        assert torch.equal(actual_bits, expected_bits), (
            tokens,
            hidden,
            topk,
            workers,
            (actual_bits != expected_bits).nonzero()[:8].tolist(),
            actual[:2, :8],
            expected[:2, :8],
        )


def test_native_unpermute(tmp_path):
    device = os.environ.get("MEGAMOE_NPU_DEVICE")
    if device is None:
        pytest.skip("set MEGAMOE_NPU_DEVICE for native Unpermute")
    subprocess.run(
        [sys.executable, str(Path(__file__)), device],
        env={**os.environ, "CATLASS_DSL_CACHE_DIR": str(tmp_path)},
        check=True,
        timeout=300,
    )


if __name__ == "__main__":
    run_probe(sys.argv[1])
