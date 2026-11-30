# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""完整单 launch MegaMoE：wave 分核、数值、原生编译和可选设备回归。"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")

from examples.mega_moe import compute, mega_moe
from examples.mega_moe.constants import OUTPUT_SENTINEL
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import reference


def small_layout(tokens=257, hidden=64, intermediate=128, max_output=1028):
    return FusedLayout(
        world=2,
        experts_per_rank=3,
        topk=2,
        capacity=tokens + 3,
        hidden=hidden,
        max_output=max_output,
        m_groups_per_wave=1,
        intermediate=intermediate,
        tokens=tokens,
        debug_intermediates=True,
    )


@pytest.mark.parametrize("tokens", [1, 256, 257, 4095, 4096, 8192])
@pytest.mark.parametrize("workers", [1, 3, 13])
def test_device_wave_control_flow_matches_cpp_reference(monkeypatch, tokens, workers):
    # 执行设备调度函数本身的 Python body，仅替换硬件访问与投影。
    # 覆盖空专家、专家内跨 wave、空核、反向 GMM2 和独立轮转起点。
    layout = small_layout(tokens=tokens, hidden=576, intermediate=384, max_output=10000)
    counts = [0, 1025, 511]
    prefix = [0, 0, 500, 1025, 1200, sum(counts)]
    slices = reference.wave_plan(counts, 1)
    wave_by_slice = {(expert, begin): wave for wave, expert, begin, _rows, _base in slices}
    schedule = compute.schedule
    monkeypatch.setattr(compute.tla, "Int32", int)
    monkeypatch.setattr(compute.tla, "const_expr", bool)
    monkeypatch.setattr(schedule, "prefix_value", lambda _p, _worker, index: prefix[index])
    monkeypatch.setattr(schedule, "plan_next_expert_slice", schedule.plan_next_expert_slice.__wrapped__)
    monkeypatch.setattr(schedule, "first_owned_tile", schedule.first_owned_tile.__wrapped__)
    observed = []

    def project(*args):
        expert, begin, base, rows, first, tiles, worker, jobs, seq, second, _layout = args[12:]
        observed.append(
            (
                "gmm2" if second else "gmm1",
                wave_by_slice[expert, begin],
                expert,
                begin,
                base,
                rows,
                first,
                tiles,
                worker,
            )
        )
        return seq if second else seq + (tiles - first + jobs - 1) // jobs

    monkeypatch.setattr(compute, "compute_gmm_slice", project)
    produced = []

    def prologue(*args):
        expert, rows, first, tiles, _jobs, second, _layout = args[4:]
        produced.append(("gmm2" if second else "gmm1", expert, rows, first, tiles))

    monkeypatch.setattr(compute, "produce_weight_slice", prologue)
    for worker in range(workers):
        observed.clear()
        compute.run_waves.__wrapped__(*[None] * 22, worker, workers, False, layout)
        expected = []
        starts = {"gmm1": 0, "gmm2": 0}
        for phase, wave in reference.compute_order(counts, 1, tokens):
            for sw, expert, begin, rows, base in slices:
                if sw != wave:
                    continue
                if phase == "gmm1":
                    tile_n = 128 if tokens <= 256 else 256
                    n_tiles = (layout.intermediate + tile_n - 1) // tile_n
                else:
                    n_tiles = (layout.hidden + 255) // 256
                tiles = (rows + 255) // 256 * n_tiles
                logical = worker if phase == "gmm1" else workers - 1 - worker
                first = (logical - starts[phase]) % workers
                starts[phase] = (starts[phase] + tiles) % workers
                if first < tiles:
                    expected.append((phase, wave, expert, begin, base, rows, first, tiles, worker))
        assert observed == expected
        produced.clear()
        compute.run_waves.__wrapped__(*[None] * 22, worker, workers, True, layout)
        assert produced == [(s[0], s[2], s[5], s[6], s[7]) for s in expected]


@pytest.mark.parametrize("max_output,pattern", [(777, "random"), (0, "skewed")])
def test_complete_reference_and_source_slot_returns(max_output, pattern):
    import torch

    layout = small_layout(max_output=max_output)
    inputs = reference.make_inputs(layout, pattern=pattern)
    result = reference.reference_all(inputs, layout, workers=3, epoch=0xFF)
    for item in result:
        rows = sum(item["expert_rows"])
        assert rows <= max_output
        for row in range(rows):
            peer, token, slot = item["metadata"][row, :3].tolist()
            received = result[peer]["expanded"][token * 2 + slot]
            sent = item["gmm2_output"][row]
            # Combine copies the BF16 bits, including any NaN payload.
            assert torch.equal(received.view(torch.int16), sent.view(torch.int16))
        assert (item["output"][-3:] == OUTPUT_SENTINEL).all()
        if max_output == 0:
            assert (item["output"][: layout.tokens] == 0).all()


@pytest.mark.parametrize("tokens", [256, 257, 4096])
def test_frontend_contains_all_stages_in_one_mix_kernel(tokens):
    ir = mega_moe.dump_tlair(small_layout(tokens=tokens, hidden=576, intermediate=384))
    assert mega_moe.TENSOR_NAMES[:2] == ("x_bytes", "scale_bytes")
    assert "x" not in mega_moe.TENSOR_NAMES
    assert "input_pack_" not in ir
    assert ir.count("tla.func @") + ir.count('"tla.func"()') == 1
    assert '"tla_dist.barrier_all"' not in ir
    assert ir.count('"tla_dist.shmem_ptr"') == (1 if tokens <= 256 else 2)
    assert "megamoe_cast_fp32_bf16_rint" not in ir
    assert "megamoe_create_route_indices" not in ir
    assert "megamoe_sync_mixed" not in ir
    assert "megamoe_sync_aiv" not in ir
    assert "megamoe_remote_sync_store" not in ir
    assert "megamoe_atomic_add_one" not in ir
    assert "megamoe_store_mx_scales" not in ir
    assert "megamoe_gather_mask" not in ir
    assert "megamoe_poll_backoff" not in ir
    assert "tla.arch.get_system_cycle" in ir
    assert any("tla.copy" in line and "compact" in line for line in ir.splitlines())
    assert "[0, 1, 5] : !tla.vector<64xf32>" in ir or "trait = array<i32: 0, 1, 5>" in ir
    assert sum("size_bytes = 262144" in line and "-> !tla.ptr<i8, ub" in line for line in ir.splitlines()) == 1
    assert any("tla.squeeze" in line and "store_reg = true" in line for line in ir.splitlines())
    assert any("tla.store_unalign_update" in line and "compressed = true" in line for line in ir.splitlines())
    for stage in (
        "pack_free_0extra",
        "tla.arch.get_ar",
        "tla.arch.load_bypass_dcache",
        "tla.arch.store_bypass_dcache",
        "sync_aiv_arrived",
        "sync_all_aic",
        "sync_aiv_release",
        "sync_all_aiv",
        "reset_doneextra",
        "count_written",
        "activation_computed",
        "mx_tile_written",
        "tla.simd_atomic_add",
        "combine_meta_loaded",
        "unpermute_weights_loaded",
        "tla.mmad_mx",
        'mode = "get"',
        'mode = "put"',
    ):
        assert stage in ir


@pytest.mark.parametrize("tokens", [256, 257])
def test_native_mix_compile(tokens, tmp_path):
    from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile

    if resolve_tla_dist_compile() is None or shutil.which("bishengir-compile") is None:
        pytest.skip("native CANN/DSL toolchain required")
    layout = small_layout(tokens=tokens, hidden=576, intermediate=384)
    artifact = mega_moe.tla_dist.compile(
        mega_moe.mega_moe,
        *mega_moe._fake_args(layout),
        arch_scope="aic.c310",
        cache_dir=str(tmp_path),
        **mega_moe.COMPILE_OPTIONS,
    )
    assert artifact.kernel_binary_path.is_file()


@pytest.mark.parametrize(
    "tokens,hidden,intermediate,maximum,pattern,experts,topk,workers,wave",
    [
        (1, 64, 128, 2, "random", 3, 2, 3, 1),
        (257, 64, 128, 257, "random", 3, 2, 3, 1),
        (513, 576, 384, 777, "random", 3, 2, 3, 1),
        (4096, 64, 128, 1025, "skewed", 3, 2, 3, 1),
        (257, 64, 128, 0, "skewed", 3, 2, 3, 1),
        pytest.param(3073, 64, 128, 3073, "random", 1, 1, 1, 16, id="combine_metadata_batches"),
        pytest.param(25001, 64, 128, 0, "random", 3, 3, 1, 1, id="route_batches"),
    ],
)
def test_device_single_launch(
    tokens,
    hidden,
    intermediate,
    maximum,
    pattern,
    experts,
    topk,
    workers,
    wave,
    tmp_path,
):
    device = os.environ.get("MEGAMOE_NPU_DEVICE")
    if device is None:
        pytest.skip("set MEGAMOE_NPU_DEVICE for the full device chain")
    command = [
        sys.executable,
        str(Path(mega_moe.__file__)),
        "--device",
        device,
        "--tokens",
        str(tokens),
        "--hidden",
        str(hidden),
        "--intermediate",
        str(intermediate),
        "--experts-per-rank",
        str(experts),
        "--topk",
        str(topk),
        "--max-output",
        str(maximum),
        "--block-num",
        str(workers),
        "--m-groups-per-wave",
        str(wave),
        "--repeat",
        "3",
        "--epoch",
        "0xfe",
        "--pattern",
        pattern,
        "--cache-dir",
        str(tmp_path),
    ]
    subprocess.run(command, check=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "1"})


@pytest.mark.parametrize("tokens", [256, 513, 4096])
def test_device_two_rank(tokens, tmp_path):
    devices = os.environ.get("DEEPEP_MEGAMOE_NPU_DEVICES")
    if devices is None:
        pytest.skip("set DEEPEP_MEGAMOE_NPU_DEVICES to two idle MTE-connected devices")
    if len(devices.split(",")) != 2:
        pytest.fail("DEEPEP_MEGAMOE_NPU_DEVICES must contain exactly two device IDs")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        str(Path(mega_moe.__file__)),
        "--tokens",
        str(tokens),
        "--hidden",
        "576",
        "--intermediate",
        "384",
        "--topk",
        "3",
        "--max-output",
        "777",
        "--block-num",
        "3",
        "--m-groups-per-wave",
        "1",
        "--repeat",
        "3",
        "--epoch",
        "0xfe",
        "--cache-dir",
        str(tmp_path),
    ]
    subprocess.run(
        command,
        check=True,
        timeout=300,
        env={
            **os.environ,
            "ASCEND_RT_VISIBLE_DEVICES": devices,
            "OMP_NUM_THREADS": "1",
        },
    )


def test_cli_rejects_removed_input_modes():
    result = subprocess.run(
        [sys.executable, mega_moe.__file__, "--bf16-input", "--dump-tlair"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
