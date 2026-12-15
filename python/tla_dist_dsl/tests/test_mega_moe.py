# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""完整单 launch MegaMoE：wave 分核、数值、原生编译和可选设备回归。"""

import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")

from examples.mega_moe import compute, mega_moe
from examples.mega_moe.constants import OUTPUT_SENTINEL
from examples.mega_moe.host.launcher import validate_launch_inputs
from examples.mega_moe.host.offline import dump_tlair, fake_args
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


@pytest.mark.parametrize("tokens", [1, 256, 257, 511, 512, 4096, 8192])
@pytest.mark.parametrize("workers", [1, 3, 13])
@pytest.mark.parametrize("budget", [1, 2])
def test_device_wave_control_flow_matches_cpp_reference(monkeypatch, tokens, workers, budget):
    # 执行设备调度函数本身的 Python body，仅替换硬件访问与投影。
    # 覆盖空专家、专家内跨 wave、空核、同向 GMM2 和独立轮转起点。
    layout = small_layout(tokens=tokens, hidden=576, intermediate=384, max_output=10000)
    layout = replace(layout, m_groups_per_wave=budget)
    counts = [0, 1025, 511]
    expert_counts = {(worker, expert): count for worker in range(workers) for expert, count in enumerate(counts)}
    slices = reference.wave_plan(counts, budget)
    wave_by_slice = {(expert, begin): wave for wave, expert, begin, _rows, _base in slices}
    schedule = compute.schedule
    monkeypatch.setattr(compute.tla, "Int32", int)
    monkeypatch.setattr(compute.tla, "const_expr", bool)
    monkeypatch.setattr(schedule, "plan_next_expert_slice", schedule.plan_next_expert_slice.__wrapped__)
    monkeypatch.setattr(schedule, "first_owned_tile", schedule.first_owned_tile.__wrapped__)
    monkeypatch.setattr(schedule, "next_owned_slice", schedule.next_owned_slice.__wrapped__)
    observed = []

    def project(*args, second):
        (
            expert,
            begin,
            base,
            rows,
            first,
            tiles,
            worker,
            jobs,
            seq,
            slots,
            _cube_events,
            _weight_events,
            _completion,
            _layout,
        ) = args[10:]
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
        count = 1 if second else (tiles - first + jobs - 1) // jobs
        return seq + count, slots

    monkeypatch.setattr(compute, "compute_gmm_slice", project)
    produced = []

    def prologue(
        _weights,
        _ub,
        _l1,
        expert,
        rows,
        first_tile,
        tiles,
        _workers,
        slots,
        _vec0_events,
        _cube_vec0_events,
        _layout,
        second,
    ):
        produced.append(("gmm2" if second else "gmm1", expert, rows, first_tile, tiles))
        return slots

    monkeypatch.setattr(compute, "produce_weight_slice", prologue)
    for module, functions in (
        (compute.gmm, ("begin_cube", "end_cube", "end_completion")),
        (compute.weight_prologue, ("begin_prologue", "end_prologue")),
    ):
        for name in functions:
            monkeypatch.setattr(module, name, lambda *_: None)
    from types import SimpleNamespace

    buffers = [None] * 13 + [expert_counts] + [None] * 5
    events = (SimpleNamespace(fix_done=None), None, None, None)
    for worker in range(workers):
        observed.clear()
        compute.run_waves.__wrapped__(*buffers, worker, workers, *events, layout, producer=False)
        expected = []
        starts = {"gmm1": 0, "gmm2": 0}
        for phase, wave in reference.compute_order(counts, budget, tokens):
            for sw, expert, begin, rows, base in slices:
                if sw != wave:
                    continue
                if phase == "gmm1":
                    n_tiles = layout.intermediate // 128
                else:
                    n_tiles = (layout.hidden + 255) // 256
                tiles = (rows + 255) // 256 * n_tiles
                first = (worker - starts[phase]) % workers
                starts[phase] = (starts[phase] + tiles) % workers
                if first < tiles:
                    expected.append((phase, wave, expert, begin, base, rows, first, tiles, worker))
        assert observed == expected
        produced.clear()
        compute.run_waves.__wrapped__(*buffers, worker, workers, *events, layout, producer=True)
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
            pe, token, slot = item["metadata"][row, :3].tolist()
            received = result[pe]["expanded"][token * 2 + slot]
            sent = item["gmm2_output"][row]
            # Combine copies the BF16 bits, including any NaN payload.
            assert torch.equal(received.view(torch.int16), sent.view(torch.int16))
        assert (item["output"][-3:] == OUTPUT_SENTINEL).all()
        if max_output == 0:
            assert (item["output"][: layout.tokens] == 0).all()


@pytest.mark.parametrize("tokens,expected", [(1, 6), (64, 48), (256, 48), (257, 3)])
def test_shared_default_wave_budget_and_override(tokens, expected):
    layout = FusedLayout(
        world=8,
        experts_per_rank=48,
        hidden=7168,
        intermediate=3072,
        aiv_jobs=64,
        tokens=tokens,
        capacity=tokens,
        num_shared_experts=1,
    )
    assert layout.dispatch.m_groups_per_wave == expected
    assert replace(layout, m_groups_per_wave=1).dispatch.m_groups_per_wave == 1


@pytest.mark.parametrize("count", [-1, 9, True, 1.5])
def test_shared_expert_count_range(count):
    with pytest.raises(ValueError, match="num_shared_experts"):
        replace(small_layout(), num_shared_experts=count)


def test_shared_experts_run_on_local_tokens_when_all_routes_are_clipped():
    import torch

    layout = replace(small_layout(tokens=3, max_output=0), num_shared_experts=2)
    inputs = reference.make_inputs(layout, pattern="skewed")
    results = reference.reference_all(inputs, layout)
    for result in results:
        assert sum(result["expert_rows"]) == 0
        shared = result["shared_result"].reshape(2, layout.tokens, layout.hidden).float()
        assert shared[0].any() and shared[1].any()
        assert torch.equal(result["output"][: layout.tokens], (shared[0] + shared[1]).bfloat16())
        assert (result["output"][layout.tokens :] == OUTPUT_SENTINEL).all()
    assert not torch.equal(results[0]["output"], results[1]["output"])


def test_shared_experts_accumulate_before_final_bf16_rounding():
    import torch

    from examples.mega_moe.validation.combine_reference import reference_unpermute

    layout = replace(small_layout(tokens=1).combine, num_shared_experts=2)
    expanded = torch.ones((layout.topk, layout.hidden), dtype=torch.bfloat16)
    weights = torch.tensor([[1.0, 2.0**-9]])
    shared = torch.full((2, layout.hidden), 2.0**-9, dtype=torch.bfloat16)
    output = reference_unpermute(expanded, weights, layout, shared)
    assert (output[0] == 1 + 2.0**-7).all()


def test_prepare_shared_weights_preserves_fp8_bytes_and_planar_gate_order():
    import torch

    from examples.mega_moe.host.weights import prepare_shared_weights

    layout = replace(small_layout(tokens=1), num_shared_experts=2)
    inputs = reference.make_inputs(layout)
    pairs = inputs["shared_l1"], inputs["shared_l2"]
    packed = prepare_shared_weights(*pairs, layout)
    for (w, s), nz, scales in zip(pairs, packed[::2], packed[1::2]):
        experts, n, k = w.shape
        restored = nz.reshape(experts, k // 32, n // 16, 16, 32).permute(0, 2, 3, 1, 4)
        assert torch.equal(restored.reshape_as(w), w.view(torch.uint8))
        assert torch.equal(scales.reshape_as(s), s)
    w, s = pairs[0]
    with pytest.raises(TypeError, match="FP8"):
        prepare_shared_weights((w.view(torch.uint8), s), pairs[1], layout)
    with pytest.raises(ValueError, match="shape"):
        prepare_shared_weights((w[:1], s[:1]), pairs[1], layout)
    with pytest.raises(ValueError, match="both"):
        prepare_shared_weights(None, pairs[1], layout)


@pytest.mark.parametrize("tokens", [256, 257, 4096])
def test_frontend_contains_all_stages_in_one_mix_kernel(tokens):
    layout = small_layout(tokens=tokens, hidden=576, intermediate=384)
    ir = dump_tlair(mega_moe.mega_moe, layout)
    assert mega_moe.TENSOR_NAMES[:2] == ("data_bytes", "scale_bytes")
    assert "x" not in mega_moe.TENSOR_NAMES
    assert "input_pack_" not in ir
    assert ir.count("tla.func @") + ir.count('"tla.func"()') == 1
    assert "tla_dist.barrier_all" not in ir
    # 输入准备和 Combine 写回后各做一次跨 rank 握手。
    assert ir.count("tla_dist.shmem_ptr") == 2
    assert "megamoe_cast_fp32_bf16_rint" not in ir
    assert "megamoe_create_route_indices" not in ir
    assert "megamoe_sync_mixed" not in ir
    assert "megamoe_sync_aiv" not in ir
    assert "megamoe_remote_sync_store" not in ir
    assert "megamoe_atomic_add_one" not in ir
    assert "megamoe_store_mx_scales" not in ir
    assert "megamoe_poll_backoff" not in ir
    assert "tla.arch.get_system_cycle" in ir
    assert "megamoe_gather_mask" not in ir
    assert any("tla.data_sync_barrier" in line and "<gm>" in line for line in ir.splitlines())
    assert any("tla.copy" in line and "compact" in line for line in ir.splitlines())
    assert "[0, 1, 5] : !tla.vector<64xf32>" in ir or "trait = array<i32: 0, 1, 5>" in ir
    assert sum("size_bytes = 262144" in line and "-> !tla.ptr<i8, ub" in line for line in ir.splitlines()) == 1
    assert any("tla.squeeze" in line and "store_reg = true" in line for line in ir.splitlines())
    assert any("tla.store_unalign_update" in line and "compressed = true" in line for line in ir.splitlines())
    entry, vector, _ = ir.partition('"tla.vector"')
    assert vector
    flag_declarations = [line for line in entry.splitlines() if "tla.flag" in line]
    for name in (
        "input_initialized",
        "pack_free_0",
        "pack_free_1",
        "pack_loaded_0",
        "pack_loaded_1",
        "route_buffer_free0",
        "route_buffer_free1",
        "route_buffer_free2",
        "route_buffer_free3",
        "route_buffer_free4",
        "route_buffer_free5",
        "route_topk_ids_free",
        "route_topk_ids_loaded",
        "route_gather_done",
        "route_put_ready",
        "route_put_done",
        "zeros_prepared",
        "reset_done",
        "count_loaded",
        "activation_loaded",
        "dispatch_ub_loaded0",
        "combine_ub_loaded0",
        "unpermute_weights_loaded",
    ):
        assert sum(f'"{name}"' in line for line in flag_declarations) == 1, name
    for stage in (
        "tla.arch.get_ar",
        "tla.arch.load_bypass_dcache",
        "tla.arch.store_bypass_dcache",
        "sync_aiv_arrived",
        "gmm1_ready0",
        "gmm2_ready",
        "sync_all_aiv",
        "prefix_written",
        "activation_computed",
        "mx_tile_written",
        "tla.simd_atomic_add",
        "unpermute_weights_loaded",
        "tla.mmad_mx",
        "tla_dist.get_nbi ",
        "tla_dist.put_nbi ",
    ):
        assert stage in ir


@pytest.mark.parametrize("tokens,shared", [(1, 1), (256, 8), (257, 2)])
def test_shared_projection_weight_load_order(tokens, shared):
    layout = replace(small_layout(tokens=tokens), num_shared_experts=shared)
    ir = dump_tlair(mega_moe.mega_moe, layout)
    early, vector, rest = ir.partition('"tla.vector"')
    assert vector and "tla.cube" in early and "tla.mmad_mx" in early
    assert "tla.cross_core_wait_flag" not in early
    assert ir.count('"shared_direct_b_free0"') == ir.count('"shared_direct_b_free1"') == 1
    routed_cube = rest.partition('"tla.vector"')[0]
    # AIV0 hands off the routed L1 weight slots to shared GMM2 on the Scalar pipe.
    (handoff,) = [
        line
        for line in routed_cube.splitlines()
        if "tla.cross_core_wait_flag" in line and "#tla.pipe<scalar>" in line and "aiv_id = 0" in line
    ]
    gmm2 = routed_cube.partition(handoff)[2]
    before_wait, poll, after_wait = gmm2.partition("tla.arch.load_bypass_dcache")
    before_mmad, mmad, _ = after_wait.partition("tla.mmad_mx")
    assert poll and mmad

    def loads_fp8_weights(region):
        return any(
            "tla.copy" in line and "nZ>" in line and "f8E4M3FN, l1" in line and "f8E4M3FN, gm" in line
            for line in region.splitlines()
        )

    assert loads_fp8_weights(early)
    assert not loads_fp8_weights(before_wait)
    assert loads_fp8_weights(before_mmad)


@pytest.mark.parametrize("tokens,shared", [(256, 0), (257, 0), (257, 2)])
def test_native_mix_compile(tokens, shared, kernel_cache):
    if shutil.which("bishengir-compile") is None:
        pytest.skip("native CANN/DSL toolchain required")
    layout = small_layout(tokens=tokens, hidden=576, intermediate=384)
    layout = replace(layout, num_shared_experts=shared)
    artifact = mega_moe.tla_dist.compile(
        mega_moe.mega_moe,
        *fake_args(layout),
        **mega_moe.COMPILE_OPTIONS,
    )
    assert artifact.kernel_binary_path.is_file()


@pytest.mark.parametrize(
    "tokens,hidden,intermediate,maximum,pattern,experts,topk,workers,wave,shared",
    [
        (1, 64, 128, 2, "random", 3, 2, 3, 1, 0),
        (257, 64, 128, 257, "random", 3, 2, 3, 1, 0),
        (513, 576, 384, 777, "random", 3, 2, 3, 1, 0),
        (4096, 64, 128, 1025, "skewed", 3, 2, 3, 1, 0),
        (257, 64, 128, 0, "skewed", 3, 2, 3, 1, 0),
        pytest.param(3073, 64, 128, 3073, "random", 1, 1, 1, 16, 0, id="combine_multiple_ring_turns"),
        pytest.param(25001, 64, 128, 0, "random", 3, 3, 1, 1, 0, id="route_batches"),
        pytest.param(1, 256, 256, 4, "random", 3, 2, 8, 1, 8, id="shared_decode"),
        pytest.param(11, 64, 128, 0, "skewed", 3, 2, 3, 1, 2, id="shared_only_after_clipping"),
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
    shared,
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
        "--num-shared-experts",
        str(shared),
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


@pytest.mark.parametrize(
    "tokens,shared,maximum",
    [
        (256, 0, 777),
        (513, 0, 777),
        (4096, 0, 777),
        (513, 2, 777),
        # 两次握手之间没有路由计算，多轮启动同时覆盖 epoch 回绕。
        pytest.param(1, 0, 0, id="all_routes_clipped"),
    ],
)
def test_device_two_rank(tokens, shared, maximum, tmp_path):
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
        "--num-shared-experts",
        str(shared),
        "--intermediate",
        "384",
        "--topk",
        "3",
        "--max-output",
        str(maximum),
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


@pytest.fixture
def launch_inputs():
    torch = pytest.importorskip("torch")
    layout = small_layout(tokens=64)
    tensors = {
        "data_bytes": torch.empty((layout.tokens, layout.hidden), dtype=torch.uint8),
        "scale_bytes": torch.empty((layout.tokens, layout.dispatch.scale_bytes), dtype=torch.uint8),
        "topk_ids": torch.arange(layout.topk, dtype=torch.int32).repeat(layout.tokens),
        "topk_weights": torch.empty((layout.tokens, layout.topk), dtype=torch.float32),
        "rank_sync": torch.zeros((mega_moe.protocol.sync_words(layout.aiv_jobs), 1), dtype=torch.int32),
    }
    return layout, tensors


@pytest.mark.parametrize("name", ["data_bytes", "scale_bytes"])
def test_launch_requires_prequantized_input_bytes(name, launch_inputs):
    layout, tensors = launch_inputs
    tensors[name] = tensors[name].bfloat16()
    with pytest.raises(TypeError, match=rf"{name} must use torch\.uint8 storage"):
        validate_launch_inputs(tensors, layout, layout.aiv_jobs // 2)


@pytest.mark.parametrize("invalid", [-1, 6, 1])
def test_direct_launch_rejects_out_of_range_and_duplicate_ids(launch_inputs, invalid):
    layout, tensors = launch_inputs
    tensors["topk_ids"][0] = invalid
    with pytest.raises(ValueError, match="topk_ids"):
        validate_launch_inputs(tensors, layout, layout.aiv_jobs // 2)


def test_launch_requires_matching_shared_experts(launch_inputs):
    from examples.mega_moe.host.offline import fake_shared_experts

    layout, tensors = launch_inputs
    workers = layout.aiv_jobs // 2
    shared_layout = replace(layout, num_shared_experts=1)
    with pytest.raises(ValueError, match="shared expert weights and workspace are required"):
        validate_launch_inputs(tensors, shared_layout, workers)

    shared = fake_shared_experts(shared_layout)
    with pytest.raises(ValueError, match="shared must be None"):
        validate_launch_inputs(tensors, layout, workers, shared=shared)

    validate_launch_inputs(tensors, shared_layout, workers, shared=shared)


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
