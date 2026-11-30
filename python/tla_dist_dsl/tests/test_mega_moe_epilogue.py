# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tile MX quantization: DSL SAT/RINT, compact scales and tail rows."""

import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import pytest
from catlass import tla

import catccos  # noqa: F401
from examples.mega_moe.activation import (
    mx_quant_buffers,
    quantize_ub,
    store_mx_scales,
)
from examples.mega_moe.layouts import ActivationLayout
from examples.mega_moe.validation import frontend as upstream
from examples.mega_moe.validation.combine_reference import quantize_activation

SCALE_COLUMN = 4


@tla.kernel
def quant_probe(
    inp: tla.Tensor,
    output: tla.Tensor,
    scales: tla.Tensor,
    rows: tla.Int32,
    columns: tla.Int32,
    scale_stride: tla.Constexpr[int],
):
    layout = ActivationLayout()
    ub = tla.allocate(layout.scratch_bytes, tla.Int8, tla.AddressSpace.ub, 256)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        if tla.arch.sub_block_idx() == 0:
            act, out, sf, maximum, inverse = mx_quant_buffers(ub, layout)
            act_rows = tla.make_tensor(
                act.ptr,
                tla.make_layout(
                    tla.make_shape(rows, columns),
                    tla.make_stride(columns, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            out_rows = tla.make_tensor(
                out.ptr,
                tla.make_layout(
                    tla.make_shape(rows, columns),
                    tla.make_stride(columns, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            loaded = tla.flag("probe_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
            computed = tla.flag("probe_computed", tla.pipes.VECTOR, tla.pipes.MTE3)
            tla.copy(act_rows, inp)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            quantize_ub(act, out, sf, maximum, inverse, rows * columns)
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(
                tla.get_tile(output, tla.make_coord(0, 0), tla.make_shape(rows, columns)),
                out_rows,
            )
            store_mx_scales(
                scales.ptr + SCALE_COLUMN,
                tla.recast_ptr(sf.ptr, dtype=tla.UInt8),
                rows,
                columns // 32,
                scale_stride,
            )


def _run_probe(device, cache):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(device))
    for rows, width in ((1, 128), (3, 128), (17, 256), (256, 256)):
        scale_end = SCALE_COLUMN + width // 32
        scale_stride = scale_end + 4
        gen = torch.Generator().manual_seed(11)
        inp = (torch.randn((rows, width), generator=gen) * 32).bfloat16()
        inp[0, :32] = torch.tensor(
            [
                256,
                -448,
                1.0625,
                1.1875,
                2**-10,
                3 * 2**-10,
                -0.0,
                0.0,
                448,
                -448,
                464,
                -464,
                480,
                -480,
                500,
                -500,
            ]
            * 2
        )
        if rows > 1:
            inp[1, :32] = 0
            inp[1, 32] = float("inf")
            inp[1, 64] = float("nan")
        inp_npu = inp.npu()

        out = torch.full((rows + 3, width), 0xA5, dtype=torch.uint8).npu()
        scales = torch.full((rows + 3, scale_stride), 0xA5, dtype=torch.uint8).npu()
        views = [upstream._to_tla(x) for x in (inp_npu, out, scales)]
        args = (*views, tla.Int32(rows), tla.Int32(width))
        artifact = upstream.tla_dist.compile(
            quant_probe,
            *args,
            scale_stride,
            arch_scope="aic.c310",
            cache_dir=str(cache),
            **upstream.COMPILE_OPTIONS,
        )
        artifact(*args, block_num=1)
        torch.npu.synchronize()
        actual, sf = out.cpu(), scales.cpu()
        assert (actual[rows:] == 0xA5).all()
        assert (sf[rows:] == 0xA5).all()
        assert (sf[:rows, :SCALE_COLUMN] == 0xA5).all()
        assert (sf[:rows, scale_end:] == 0xA5).all()
        actual, sf = actual[:rows], sf[:rows, SCALE_COLUMN:scale_end]
        gold_data, gold_sf = quantize_activation(inp)
        assert torch.equal(actual, gold_data), (
            f"data mismatch rows={rows} width={width}: {(actual != gold_data).nonzero()[:10]}"
        )
        assert torch.equal(sf, gold_sf), f"scale mismatch rows={rows} width={width}: {sf} vs {gold_sf}"


def test_tile_quantization(tmp_path):
    device = os.environ.get("MEGAMOE_NPU_DEVICE")
    if device is None:
        pytest.skip("set MEGAMOE_NPU_DEVICE to validate DSL tile MX quant")
    subprocess.run(
        [sys.executable, str(Path(__file__)), device, str(tmp_path)],
        check=True,
        timeout=180,
    )


if __name__ == "__main__":
    _run_probe(sys.argv[1], Path(sys.argv[2]))
