# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile Matmul-ReduceScatter to frontend IR without NPU execution."""

from pathlib import Path
import runpy

import pytest

import catccos  # noqa: F401 - bootstrap the pinned Catlass package

pytest.importorskip("catlass._mlir.ir", reason="the native MLIR Python package is not installed")


def test_matmul_reduce_scatter_emits_communication_ir():
    source = Path(__file__).resolve().parents[1] / "examples/fusion_ops/matmul_reduce_scatter.py"
    module = runpy.run_path(str(source))
    ir = module["dump_tlair"]()
    copies = [line for line in ir.splitlines() if "tla_dist.get_nbi" in line]
    assert copies
    syncs = [line for line in ir.splitlines() if "tla_dist.sync_all" in line]
    assert len(syncs) == 2
    assert all('transport = "mte"' in line for line in syncs)
    for copy in copies:
        assert "atomic_add" in copy
        assert 'transport = "mte"' in copy
    assert "tla.cross_core_set_flag" in ir
    assert "tla.cross_core_wait_flag" in ir


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "bf16"])
def test_quant_matmul_alltoall_emits_bf16_put(fmt):
    source = Path(__file__).resolve().parents[1] / "examples/fusion_ops/quant_matmul_alltoall.py"
    module = runpy.run_path(str(source))
    args = module["_parser"]().parse_args(["--format", fmt])
    tiling = module["_tiling"](args, args.rank_size)
    assert (tiling.l1_tm, tiling.l1_tn, tiling.l1_tk) == (128, 256, 512 if fmt == "mxfp4" else 256)
    assert (tiling.l0_tm, tiling.l0_tn, tiling.l0_tk) == (128, 256, 64 if fmt == "bf16" else 128)
    ir = module["dump_tlair"](args)
    copy = next(line for line in ir.splitlines() if "tla_dist.put_nbi" in line)
    assert 'transport = "mte"' in copy
    assert "bf16" in copy
    assert "atomic_add" not in copy
    assert "tla.cross_core_set_flag" in ir
    assert "tla.cross_core_wait_flag" in ir
    assert "tla_dist.barrier_all" in ir
    assert ("tla.mmad_mx" in ir) == (fmt != "bf16")


@pytest.mark.parametrize(
    "size, group, transports",
    [(2, 2, {"udma"}), (2, 1, {"rdma"}), (32, 16, {"udma", "rdma"})],
)
def test_quant_alltoall_network_routes(size, group, transports):
    source = Path(__file__).resolve().parents[1] / "examples/fusion_ops/quant_matmul_alltoall.py"
    module = runpy.run_path(str(source))
    args = module["_parser"]().parse_args(
        ["--rank-size", str(size), "--group-size", str(group), "--m", "385", "--n", str(size * 256)]
    )
    tiling = module["_tiling"](args, size)
    tx_shape = module["_tensor_specs"](args, size, tiling)[4][1]
    # M=385 selects two 128-row tiles per round.
    assert tx_shape == (module["WORKSPACE_STAGES"] * size * 2 * tiling.l1_tm, args.n // size)
    ir = module["dump_tlair"](args)
    copies = [line for line in ir.splitlines() if "tla_dist.put_nbi" in line]
    waits = [line for line in ir.splitlines() if "tla_dist.quiet" in line]
    assert "tla.simd_atomic_add" in ir
    assert "tla.arch.load_bypass_dcache" in ir
    assert "tla.arch.store_bypass_dcache" in ir
    assert "tla_dist.wait_op" in ir
    assert len(copies) == 2 * len(transports)  # payload and final Ready PUT
    for transport in transports:
        attr = f'transport = "{transport}"'
        assert any(attr in line and "bf16" in line for line in copies)
        assert any(attr in line and "ptr<i32," in line for line in copies)
        # In program order: slot reuse drain, data PUT, UDMA-only pre-Ready drain, Ready PUT, final drain.
        ops = [
            line
            for line in ir.splitlines()
            if attr in line and ("tla_dist.quiet" in line or "tla_dist.put_nbi" in line)
        ]
        assert [line in waits for line in ops] == (
            [True, False, True, False, True] if transport == "udma" else [True, False, False, True]
        )
    assert "tla_dist.barrier_all" not in ir
