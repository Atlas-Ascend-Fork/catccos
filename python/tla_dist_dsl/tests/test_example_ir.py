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


@pytest.mark.parametrize(
    "fmt,ranks,group,routes",
    [
        ("bf16", 2, 0, {"mte"}),
        ("bf16", 2, 2, {"udma"}),
        ("mxfp8", 2, 2, {"udma"}),
        ("bf16", 2, 1, {"rdma"}),
        ("mxfp8", 2, 1, {"rdma"}),
        ("mxfp8", 4, 2, {"udma", "rdma"}),
    ],
)
def test_alltoall_matmul_window_kernel(fmt, ranks, group, routes):
    source = Path(__file__).resolve().parents[1] / "examples/fusion_ops/alltoall_matmul.py"
    module = runpy.run_path(str(source))
    args = module["_parser"]().parse_args(
        [
            "--format",
            fmt,
            "--rank-size",
            str(ranks),
            "--group-size",
            str(group),
            "--m",
            "513",
            "--n",
            "272",
            "--k",
            str(ranks * (319 if fmt == "bf16" else 320)),
            "--window-rows",
            "256",
            "--ring-slots",
            "2",
        ]
    )
    tiling = module["_tiling"](args, ranks)
    assert (tiling.l1_tm, tiling.l1_tn, tiling.l0_tm, tiling.l0_tn) == (256, 256, 256, 256)
    assert (tiling.l1_tk, tiling.l0_tk) == ((128, 64) if fmt == "bf16" else (64, 64))
    specs = module["_tensor_specs"](args, ranks, group)
    local_k = args.k // ranks
    assert specs[0][1] == (ranks * args.m, local_k)
    assert specs[1][1] == (args.k, args.n)
    assert specs[4][1] == (args.ring_slots * (ranks - 1) * args.window_rows, local_k)
    tx_slots = (ranks - group) * args.ring_slots if group else 0
    assert specs[8][1] == ((tx_slots * args.window_rows, local_k) if tx_slots else (1, 1))
    if fmt == "mxfp8":
        assert specs[9][1][0] == specs[8][1][0]
    # 检查各通信路径的分片传输和窗口同步指令。
    ir = module["dump_tlair"](args)
    assert ir.count("tla_dist.submit_state") == int("udma" in routes)
    for route in routes:
        ops = [line for line in ir.splitlines() if f'transport = "{route}"' in line]
        puts = [line for line in ops if "tla_dist.put_nbi" in line]
        if route == "mte":
            assert any("bf16" in line for line in puts)
            assert ir.count("tla_dist.shmem_ptr") == 2
            continue

        # 先读回 Free，再发送 A 和可选的缩放因子，最后发布 Ready。
        assert len(puts) == (3 if fmt == "mxfp8" else 2)
        assert all("ptr<bf16," in payload for payload in puts[:-1])
        assert "ptr<i32," in puts[-1]
        assert "tla_dist.get_nbi" in ops[0] and "ptr<i32," in ops[0]
        assert "tla_dist.quiet" in ops[1] and "tla_dist.quiet" in ops[-1]
        if route == "udma":
            # 检查 UDMA 是否在发送 Ready 时一并提交数据。
            assert "action =" not in ops[0]
            assert ops[2:-1] == puts
            for payload in puts[:-1]:
                assert 'action = "defer"' in payload and "order = 5 : i32" in payload
            assert 'action = "submit"' in puts[-1] and "order = 6 : i32" in puts[-1]
        if route == "rdma":
            # RDMA 复用发送槽前还需等待旧传输完成。
            assert "tla_dist.quiet" in ops[2]
            assert ops[3:-1] == puts
    assert ("tla.mmad_mx" in ir) == (fmt == "mxfp8")
    assert "tla.mmad" in ir
    assert "compute_order<N_FIRST>" in ir
    for operand in ("a", "b"):
        for name, count in ((f"l1{operand}_free", 3), (f"l1{operand}_ready", 3), (f"l0{operand}_free", 2)):
            for index in range(count):
                assert f'tla.flag "{name}{index}"' in ir
    assert any("tla.CopyL0C2DstParams" in line and "unit_flag = 3" in line for line in ir.splitlines())
    assert "tla_dist.wait_op" not in ir
    assert "tla.arch.load_bypass_dcache" in ir
    assert "tla.arch.store_bypass_dcache" in ir


@pytest.mark.parametrize("fmt,k", [("bf16", 12288), ("mxfp8", 8192)])
def test_alltoall_matmul_ep8_buffers(fmt, k):
    source = Path(__file__).resolve().parents[1] / "examples/fusion_ops/alltoall_matmul.py"
    module = runpy.run_path(str(source))
    args = module["_parser"]().parse_args(
        ["--format", fmt, "--rank-size", "8", "--group-size", "8", "--m", "4518", "--n", "4096", "--k", str(k)]
    )
    tiling = module["_tiling"](args, 8)
    assert tiling.scale_factor_k == (4 if fmt == "mxfp8" else 1)
    ir = module["dump_tlair"](args)
    # 检查 8 卡配置下通信、矩阵分块和缩放因子的缓冲区大小。
    allocations = [line for line in ir.splitlines() if "tla.alloc_ptr" in line]
    assert any("size_bytes = 576" in line and ", ub," in line for line in allocations)
    assert sum("size_bytes = 196608" in line and ", l1," in line for line in allocations) == 2
    for space in ("l0a", "l0b"):
        assert any("size_bytes = 65536" in line and f", {space}," in line for line in allocations)
    scales = [line for line in allocations if "size_bytes = 24576" in line and ", l1," in line]
    assert len(scales) == (2 if fmt == "mxfp8" else 0)
