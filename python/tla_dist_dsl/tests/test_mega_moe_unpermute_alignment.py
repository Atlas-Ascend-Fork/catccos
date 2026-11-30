# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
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
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import pytest
from catlass import tla

import catccos  # noqa: F401
from examples.mega_moe import combine
from examples.mega_moe.constants import COMPILE_OPTIONS
from examples.mega_moe.layouts import CombineLayout
from examples.mega_moe.policy import unpermute_configs
from examples.mega_moe.validation import frontend
from examples.mega_moe.validation.combine_reference import reference_unpermute


def test_target_configuration_matches_cpp():
    config = unpermute_configs(512, 7168, 6, 56)
    assert config.full_job_count == 51
    assert (config.full.input_buffers, config.full.tokens_per_batch) == (5, 10)
    assert (config.tail.input_buffers, config.tail.tokens_per_batch) == (5, 2)
    assert config.full.accumulator_offset == 86016
    assert config.full.weights_offset == 258048
    assert config.full.scratch_bytes == 258304


@tla.kernel
def unpermute_probe(
    expanded: tla.Tensor,
    weights: tla.Tensor,
    output: tla.Tensor,
    _layout: CombineLayout,
):
    ub = tla.allocate(262144, tla.Int8, tla.AddressSpace.ub, 256)
    # 与完整算子一样使用每组 AIC+AIV0+AIV1；纯 AIV launch 不是这个 block_num 契约。
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        combine.unpermute(
            expanded,
            weights,
            output,
            ub,
            tla.arch.block_idx() * 2 + tla.arch.sub_block_idx(),
            tla.arch.block_num() * 2,
            _layout,
        )


def run_probe(device, cache):
    import torch
    import torch_npu  # noqa: F401

    from catccos import tla_dist

    torch.npu.set_device(int(device))
    for tokens, hidden, topk, workers in [
        (257, 64, 1, 3),
        (513, 576, 3, 3),
        (512, 7168, 6, 28),
        (25001, 64, 6, 1),
    ]:
        layout = CombineLayout(hidden=hidden, tokens=tokens, topk=topk, aiv_jobs=workers * 2)
        generator = torch.Generator().manual_seed(917)
        expanded = (torch.randn((layout.expanded_rows, hidden), generator=generator) * 32).bfloat16()
        weights = torch.randn((tokens, topk), generator=generator)
        expected = reference_unpermute(expanded, weights, layout)
        output = torch.full_like(expected, -91).npu()
        args = (
            *[frontend._to_tla(t) for t in (expanded.npu(), weights.npu(), output)],
            layout,
        )
        artifact = tla_dist.compile(
            unpermute_probe,
            *args,
            arch_scope="aic.c310",
            cache_dir=str(cache),
            **COMPILE_OPTIONS,
        )
        artifact(*args, block_num=workers)
        torch.npu.synchronize()
        actual = output.cpu()
        assert torch.equal(actual, expected), (
            tokens,
            hidden,
            topk,
            workers,
            (actual != expected).nonzero()[:8].tolist(),
            actual[:2, :8],
            expected[:2, :8],
        )


def test_native_unpermute(tmp_path):
    device = os.environ.get("MEGAMOE_NPU_DEVICE")
    if device is None:
        pytest.skip("set MEGAMOE_NPU_DEVICE for native Unpermute")
    subprocess.run(
        [sys.executable, str(Path(__file__)), device, str(tmp_path)],
        check=True,
        timeout=300,
    )


if __name__ == "__main__":
    run_probe(sys.argv[1], Path(sys.argv[2]))
