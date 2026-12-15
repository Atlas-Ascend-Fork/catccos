# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MegaMoE host 侧：布局默认值、设备 tensor 与离线参数的一致性、权重打包、离线参数和命令行入口。"""

from contextlib import ExitStack
from dataclasses import fields, replace
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")

import numpy as np
import torch

from examples.mega_moe.constants import BYTE_SENTINEL, FLOAT32_MAX, OUTPUT_SENTINEL, SENTINEL, WEIGHT_SENTINEL
from examples.mega_moe.host import workspace
from examples.mega_moe.host.layout import mega_moe_layout
from examples.mega_moe.host.launcher import DEFAULT_HEAP_SIZE, MegaMoEInputs, MegaMoELauncher, operand_specs
from examples.mega_moe.host.offline import fake_args, validate_launch
from examples.mega_moe.host.tensor_utils import get_block_num
from examples.mega_moe.host.weights import (
    MegaMoEWeights,
    pack_weights,
    prepare_gmm1_weights,
    prepare_gmm2_scales,
    prepare_gmm2_weights,
    prepare_nz_weights,
    prepare_shared_weights,
)
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.mega_moe import TENSOR_NAMES
from examples.mega_moe.protocol import sync_words
from examples.mega_moe.shared_experts import SharedExpertTensors, workspace_shapes
from examples.mega_moe.validation import checks, runner

WORKERS = 3
# TLA 假 tensor 的 dtype 名称。
TLA_NAMES = {torch.uint8: "u8", torch.int32: "i32", torch.int8: "i8", torch.bfloat16: "bf16", torch.float32: "f32"}
# kernel 参数名 -> 上板时该 tensor 的 torch dtype。
TENSOR_DTYPES = {
    "data_bytes": torch.uint8,
    "scale_bytes": torch.uint8,
    "topk_ids": torch.int32,
    "packed": torch.uint8,
    "route_counts": torch.int32,
    "expert_counts": torch.int32,
    "routes": torch.int32,
    "prefix": torch.int32,
    "count_ready": torch.int32,
    "data": torch.uint8,
    "scales": torch.uint8,
    "metadata": torch.int32,
    "dispatch_ready": torch.int32,
    "weights": torch.int8,
    "weight_scales": torch.uint8,
    "gate_up": torch.bfloat16,
    "gmm1_ready": torch.int32,
    "activation": torch.bfloat16,
    "activation_ready": torch.int32,
    "weight2": torch.int8,
    "weight_scales2": torch.uint8,
    "topk_weights": torch.float32,
    "quant_data": torch.uint8,
    "quant_scales": torch.uint8,
    "quant_ready": torch.int32,
    "gmm2_output": torch.bfloat16,
    "gmm2_ready": torch.int32,
    "expanded": torch.bfloat16,
    "output": torch.bfloat16,
    "rank_sync": torch.int32,
}
# 由调用方拷入、不属于工作区的 kernel 参数。
OPERAND_NAMES = (
    "data_bytes",
    "scale_bytes",
    "topk_ids",
    "weights",
    "weight_scales",
    "weight2",
    "weight_scales2",
    "topk_weights",
)
ROUTED_NAMES = ("weights", "weight_scales", "weight2", "weight_scales2")
SHARED_WEIGHT_NAMES = ("weight1", "scale1", "weight2", "scale2")
CLI_DESTS = {
    "tokens",
    "hidden",
    "intermediate",
    "experts_per_rank",
    "num_shared_experts",
    "topk",
    "clamp_limit",
    "input_dtype",
    "pattern",
    "seed",
    "block_num",
    "device",
    "heap_size",
    "world_size",
    "capacity",
    "ranks_per_node",
    "max_output",
    "m_groups_per_wave",
    "repeat",
    "epoch",
    "skip_golden",
    "iters",
    "warmup",
    "cache_dir",
    "force_recompile",
    "dump_tlair",
    "compile_only",
}


def _layout(**overrides):
    base = dict(world=2, tokens=513, hidden=576, intermediate=384, experts_per_rank=3, topk=2, workers=WORKERS)
    return mega_moe_layout(**{**base, **overrides})


def _planar_weights(gmm, seed):
    """DeepEP 布局的原生 NZ 权重：FP4 字节 ``[E, N, K/2]`` 与 E8M0 ``[E, N, K/64, 2]``。"""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, (gmm.experts, gmm.n, gmm.k // 2), dtype=np.uint8)
    scales = rng.integers(120, 132, (gmm.experts, gmm.n, gmm.k // 64, 2), dtype=np.uint8)
    return torch.from_numpy(data), torch.from_numpy(scales)


def _shared_weights(layout, seed):
    """共享专家的平面 FP8 权重 ``[S, N, K]`` 与 E8M0 ``[S, N, K/64, 2]``，顺序为 W1、W2。"""
    rng = np.random.default_rng(seed)
    pairs = []
    for n, k in ((2 * layout.intermediate, layout.hidden), (layout.hidden, layout.intermediate)):
        count = layout.num_shared_experts
        data = rng.uniform(-6, 6, (count, n, k)).astype(np.float32)
        scales = rng.integers(120, 132, (count, n, k // 64, 2), dtype=np.uint8)
        pairs.append((torch.from_numpy(data).to(torch.float8_e4m3fn), torch.from_numpy(scales)))
    return pairs


def _spec(tensor):
    return tuple(tensor.shape), tensor.dtype


def test_set_inputs_checks_routes_on_every_update_before_copying():
    layout = _layout(tokens=3, hidden=64, intermediate=128)
    launcher = object.__new__(MegaMoELauncher)
    launcher._layout = layout
    launcher._tensors = {k: torch.zeros(shape, dtype=dtype) for k, (shape, dtype) in operand_specs(layout).items()}
    ids = torch.tensor([[0, 5], [2, 1], [0, 3]], dtype=torch.int32)
    inputs = MegaMoEInputs(
        torch.ones(3, 64, dtype=torch.uint8), torch.ones(3, 2, dtype=torch.uint8), ids, torch.full((3, 2), 0.5)
    )
    for valid in (ids, ids.flatten()):
        launcher.set_inputs(replace(inputs, topk_ids=valid))
        assert torch.equal(launcher.tensors["topk_ids"], ids.flatten())
    for invalid, message in (
        (ids.T, "shape"),
        (ids.unsqueeze(0), "shape"),
        (ids - 1, "must be in"),
        ((ids + 1).flatten(), "must be in"),
        (torch.zeros_like(ids), "distinct"),
        (torch.zeros_like(ids.flatten()), "distinct"),
    ):
        with pytest.raises(ValueError, match=message):
            launcher.set_inputs(replace(inputs, topk_ids=invalid, data_bytes=torch.zeros_like(inputs.data_bytes)))
        assert torch.equal(launcher.tensors["data_bytes"], inputs.data_bytes)
        assert torch.equal(launcher.tensors["topk_ids"], ids.flatten())
    with pytest.raises(TypeError, match="topk_ids"):
        launcher.set_inputs(replace(inputs, topk_ids=ids.long()))


def test_close_releases_windows_and_group_once_even_if_synchronize_fails(monkeypatch):
    events = []
    launcher = object.__new__(MegaMoELauncher)
    launcher._device = 3
    launcher._grouped = True
    launcher._shmem_cleanup = ExitStack()
    for name in ("finalize", "free first", "free second"):
        launcher._shmem_cleanup.callback(events.append, name)

    def fail_sync(device):
        events.append(device)
        raise RuntimeError("failed synchronization")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=fail_sync), raising=False)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: events.append("destroy"))
    with pytest.raises(RuntimeError, match="failed synchronization"):
        launcher.close()
    launcher.close()
    assert events == [3, "free second", "free first", "finalize", "destroy"]
    assert not launcher.tensors


@pytest.mark.parametrize(
    "shared, tokens, hidden, intermediate, experts_per_rank, topk, workers",
    [(0, 513, 576, 384, 3, 2, 3), (1, 16, 192, 256, 2, 2, 1), (2, 16, 7168, 3072, 48, 6, 32)],
)
def test_device_tensors_match_offline_kernel_parameters(
    shared, tokens, hidden, intermediate, experts_per_rank, topk, workers
):
    layout = mega_moe_layout(
        world=8,
        tokens=tokens,
        hidden=hidden,
        intermediate=intermediate,
        experts_per_rank=experts_per_rank,
        topk=topk,
        workers=workers,
        num_shared_experts=shared,
    )
    tensors = {name: (tuple(shape), dtype) for name, (shape, dtype) in operand_specs(layout).items()}
    initial = workspace.initial_workspace(layout, workers)
    tensors.update({name: _spec(value) for name, value in initial.items()})
    expected = set(TENSOR_NAMES)
    if shared:
        expected |= {f"shared_{name}" for name in (*SHARED_WEIGHT_NAMES, *workspace_shapes(layout))}
    assert set(tensors) == expected
    assert set(OPERAND_NAMES).isdisjoint(initial)

    args = fake_args(layout, workers)
    routed, fake_shared = args[:-3], args[-1]
    assert len(args) == len(TENSOR_NAMES) + 3 and args[-2] == layout
    assert len(TENSOR_NAMES) == len(set(TENSOR_NAMES)) == len(routed) == len(TENSOR_DTYPES)
    for name, fake in zip(TENSOR_NAMES, routed):
        shape, dtype = tensors[name]
        assert dtype == TENSOR_DTYPES[name]
        # packed 的 Int32 视图每 4 个字节一个元素。
        fake_shape = (shape[0], shape[1] // 4) if name == "packed" else shape
        fake_dtype = "i32" if name == "packed" else TLA_NAMES[dtype]
        assert (fake.dtype, tuple(fake.origin_shape)) == (fake_dtype, fake_shape), name
    if shared:
        assert isinstance(fake_shared, SharedExpertTensors)
        assert [field.name for field in fields(fake_shared)] == [*SHARED_WEIGHT_NAMES, *workspace_shapes(layout)]
        for field in fields(fake_shared):
            shape, dtype = tensors[f"shared_{field.name}"]
            fake = getattr(fake_shared, field.name)
            assert (fake.dtype, tuple(fake.origin_shape)) == (TLA_NAMES[dtype], shape), field.name
    else:
        assert fake_shared is None


def test_fake_args_structure_and_launch_validation():
    layout = _layout()
    for workers in (1, 3, 13):
        args = fake_args(layout, workers)
        assert len(args) == len(TENSOR_NAMES) + 3
        assert args[-2] == replace(layout, aiv_jobs=workers * 2)
    assert len(fake_args()) == len(TENSOR_NAMES) + 3
    assert fake_args(workers=32)[-2] == FusedLayout(aiv_jobs=64)
    shared = fake_args(_layout(num_shared_experts=1))
    assert len(shared) == len(TENSOR_NAMES) + 3 and isinstance(shared[-1], SharedExpertTensors)
    for invalid in (0, -1, True):
        with pytest.raises(ValueError):
            fake_args(layout, invalid)
        with pytest.raises(ValueError):
            validate_launch(invalid, 0x80)
    for invalid in (0x7F, 0x100, True):
        with pytest.raises(ValueError):
            fake_args(layout, WORKERS, invalid)
        with pytest.raises(ValueError):
            validate_launch(WORKERS, invalid)
    assert validate_launch(WORKERS, 0x80) is None
    assert validate_launch(WORKERS, 0xFF) is None


@pytest.mark.parametrize("workers, budget", [(3, 2), (32, 22)])
def test_layout_defaults_build_the_expected_fused_layout(workers, budget):
    layout = _layout(workers=workers)
    assert layout == FusedLayout(
        world=2,
        experts_per_rank=3,
        topk=2,
        capacity=513,
        hidden=576,
        max_output=2 * 513 * 2,
        ranks_per_node=0,
        intermediate=384,
        tokens=513,
        clamp_limit=FLOAT32_MAX,
        aiv_jobs=2 * workers,
    )
    assert layout.m_groups_per_wave == budget
    assert layout.num_shared_experts == 0
    assert layout.debug_intermediates is False
    explicit = _layout(
        workers=workers, capacity=1024, max_output=16, m_groups_per_wave=4, num_shared_experts=2, clamp_limit=10.0
    )
    assert (explicit.capacity, explicit.max_output, explicit.m_groups_per_wave) == (1024, 16, 4)
    assert (explicit.num_shared_experts, explicit.clamp_limit, explicit.aiv_jobs) == (2, 10.0, 2 * workers)


@pytest.mark.parametrize("shared", [0, 1])
def test_workspace_start_values(shared, monkeypatch):
    layout = _layout(num_shared_experts=shared)
    initial = workspace.initial_workspace(layout, WORKERS)
    parts = {
        "rank_sync": initial["rank_sync"],
        **workspace.dispatch_workspace(layout, WORKERS),
        **workspace.combine_workspace(layout),
        **workspace.shared_workspace(layout),
    }
    assert set(parts) == set(initial)
    for name, tensor in initial.items():
        assert tensor.dtype == parts[name].dtype
        assert torch.equal(tensor, parts[name]), name
    assert set(workspace.KEPT_ACROSS_LAUNCHES) <= set(workspace.SYMMETRIC_NAMES) <= set(initial)
    assert initial["rank_sync"].shape == (sync_words(layout.aiv_jobs), 1)
    assert torch.count_nonzero(initial["rank_sync"]) == 0
    size = sum(initial[name].numel() * initial[name].element_size() for name in workspace.SYMMETRIC_NAMES)

    def unexpected_allocation(*_args, **_kwargs):
        pytest.fail("SHMEM size estimation must not allocate tensors")

    monkeypatch.setattr(torch, "empty", unexpected_allocation)
    assert workspace.symmetric_bytes(layout, WORKERS) == size
    assert size > 0


def test_live_counts_start_at_zero_and_padding_keeps_sentinels():
    layout = _layout()
    initial = workspace.initial_workspace(layout, WORKERS)
    d = layout.dispatch
    assert (initial["count_ready"] == 0).all()
    assert (initial["gmm1_ready"][:WORKERS] == 0).all()
    assert (initial["gmm1_ready"][WORKERS:] == SENTINEL).all()
    for name in ("dispatch_ready", "activation_ready", "quant_ready", "gmm2_ready"):
        assert (initial[name][: d.experts_per_rank, : d.ready_tiles * d.ready_words] == 0).all(), name
        assert (initial[name][d.experts_per_rank :] == SENTINEL).all(), name
    counts = initial["route_counts"]
    if d.decode:
        assert (counts[: d.world, : d.experts_per_rank] == 0).all()
        assert (counts[d.world :] == SENTINEL).all()
        assert (counts[:, d.experts_per_rank :] == SENTINEL).all()
    else:
        assert (counts[: d.experts_per_rank] == 0).all()
        assert (counts[d.experts_per_rank :] == SENTINEL).all()
    rows = layout.tokens * d.topk
    assert (initial["expanded"][:rows] == 0).all()
    assert (initial["expanded"][rows:] == OUTPUT_SENTINEL).all()
    assert (initial["output"][layout.tokens :] == OUTPUT_SENTINEL).all()
    for name in ("packed", "data", "scales"):
        assert initial[name].dtype == torch.uint8
        assert (initial[name] == BYTE_SENTINEL).all(), name
    for name in ("gate_up", "activation", "gmm2_output"):
        assert initial[name].dtype == torch.bfloat16
        assert (initial[name] == OUTPUT_SENTINEL).all(), name


def test_poison_marks_only_sentinel_slots():
    layout = mega_moe_layout(
        world=2, tokens=16, hidden=192, intermediate=128, experts_per_rank=2, topk=2, workers=WORKERS, max_output=16
    )
    initial = workspace.initial_workspace(layout, WORKERS)
    before = {name: value.clone() for name, value in initial.items()}
    workspace.poison_sentinels(initial, layout, WORKERS)
    poison = workspace.POISON
    assert (initial["count_ready"] == poison).all()
    assert (initial["gmm1_ready"][:WORKERS] == poison).all()
    assert torch.equal(initial["gmm1_ready"][WORKERS:], before["gmm1_ready"][WORKERS:])
    d = layout.dispatch
    for name in ("dispatch_ready", "activation_ready", "quant_ready", "gmm2_ready"):
        assert (initial[name][: d.experts_per_rank, : d.ready_tiles * d.ready_words] == poison).all(), name
        assert torch.equal(initial[name][d.experts_per_rank :], before[name][d.experts_per_rank :]), name
    # max_output 容不下全部 token 都路由到本卡专家时，expanded 的有效槽也写入哨兵。
    assert d.max_output < layout.world * layout.tokens * min(d.topk, d.experts_per_rank)
    rows = layout.tokens * d.topk
    assert (initial["expanded"][:rows] == poison).all()
    assert torch.equal(initial["expanded"][rows:], before["expanded"][rows:])
    for name in ("route_counts", "packed", "output", "rank_sync"):
        assert torch.equal(initial[name], before[name]), name
    # 默认 max_output 下不触碰 expanded。
    full_layout = _layout()
    full = workspace.initial_workspace(full_layout, WORKERS)
    expanded = full["expanded"].clone()
    workspace.poison_sentinels(full, full_layout, WORKERS)
    assert torch.equal(full["expanded"], expanded)


@pytest.mark.parametrize("layer", ["gmm1", "gmm2"])
def test_prepare_nz_weights_reorders_bytes_and_keeps_guard_rows(layer):
    gmm = getattr(_layout(), layer)
    data, scales = _planar_weights(gmm, 1)
    experts = gmm.experts
    weights, scale_bytes = prepare_nz_weights(data.numpy(), scales, gmm)
    assert (tuple(weights.shape), weights.dtype) == ((experts + 1, gmm.weight_stride), torch.int8)
    assert (tuple(scale_bytes.shape), scale_bytes.dtype) == ((experts + 1, gmm.weight_scale_stride), torch.uint8)
    assert (weights[experts:] == WEIGHT_SENTINEL).all()
    assert (weights[:experts, gmm.weight_bytes :] == WEIGHT_SENTINEL).all()
    assert (scale_bytes[experts:] == BYTE_SENTINEL).all()
    assert (scale_bytes[:experts, gmm.n * gmm.scale_groups :] == BYTE_SENTINEL).all()
    expected = data.reshape(experts, gmm.n // 16, 16, gmm.k // 32, 16).permute(0, 3, 1, 2, 4).reshape(experts, -1)
    assert torch.equal(weights[:experts, : gmm.weight_bytes].contiguous().view(torch.uint8), expected)
    assert torch.equal(scale_bytes[:experts, : gmm.n * gmm.scale_groups], scales.reshape(experts, -1))


def test_prepare_nz_weights_rejects_mismatched_shapes():
    gmm = _layout().gmm1
    data, scales = _planar_weights(gmm, 1)
    experts = gmm.experts
    for bad_data, bad_scales in (
        (data[:, :-1], scales),
        (data, scales[..., :1]),
        (data.reshape(experts, -1), scales),
    ):
        with pytest.raises(ValueError):
            prepare_nz_weights(bad_data, bad_scales, gmm)


@pytest.mark.parametrize("size", [0, 1, 3, 5])
def test_shared_weights_require_both_layers_and_scales(size):
    with pytest.raises(ValueError, match="exactly four"):
        MegaMoEWeights(None, None, None, None, shared=(torch.empty(1),) * size)


def test_pack_weights_rejects_shared_weights_for_routed_only_layout():
    layout = _layout(tokens=1, hidden=64, intermediate=128)
    with pytest.raises(ValueError, match="num_shared_experts is zero"):
        pack_weights(layout, *_planar_weights(layout.gmm1, 1), *_planar_weights(layout.gmm2, 2), shared_l1=())


@pytest.mark.parametrize("shared", [0, 1, 2])
def test_pack_weights_equals_the_stage_functions(shared):
    layout = _layout(num_shared_experts=shared)
    raw1, raw2 = _planar_weights(layout.gmm1, 1), _planar_weights(layout.gmm2, 2)
    w1, s1 = prepare_nz_weights(*raw1, layout.gmm1)
    w2, s2 = prepare_nz_weights(*raw2, layout.gmm2)
    shared_l1 = shared_l2 = None
    if shared:
        shared_l1, shared_l2 = _shared_weights(layout, 3)
    packed = pack_weights(layout, w1, s1, w2, s2, shared_l1, shared_l2)
    raw_packed = pack_weights(layout, *raw1, *raw2, shared_l1, shared_l2)
    for (name, tensor), (raw_name, raw_tensor) in zip(packed.named_tensors(), raw_packed.named_tensors(), strict=True):
        assert name == raw_name and torch.equal(tensor, raw_tensor)
    weights, weight_scales = prepare_gmm1_weights(w1, s1, layout)
    assert torch.equal(packed.weights, weights)
    assert torch.equal(packed.weight_scales, weight_scales)
    assert torch.equal(packed.weight2, prepare_gmm2_weights(w2, layout))
    assert torch.equal(packed.weight_scales2, prepare_gmm2_scales(s2, layout))
    expected = list(ROUTED_NAMES)
    if shared:
        expected += [f"shared_{name}" for name in SHARED_WEIGHT_NAMES]
        stage = prepare_shared_weights(shared_l1, shared_l2, layout)
        assert len(packed.shared) == len(stage)
        for packed_tensor, stage_tensor in zip(packed.shared, stage):
            assert torch.equal(packed_tensor.view(torch.uint8), stage_tensor.view(torch.uint8))
    else:
        assert packed.shared is None
    assert [name for name, _ in packed.named_tensors()] == expected
    specs = operand_specs(layout)
    for name, tensor in packed.named_tensors():
        assert (tuple(tensor.shape), tensor.dtype) == (tuple(specs[name][0]), specs[name][1]), name


def test_prepare_picks_one_rank_and_packs_its_weights():
    layout = _layout(num_shared_experts=1)
    w1, s1 = prepare_nz_weights(*_planar_weights(layout.gmm1, 1), layout.gmm1)
    w2, s2 = prepare_nz_weights(*_planar_weights(layout.gmm2, 2), layout.gmm2)
    shared_l1, shared_l2 = _shared_weights(layout, 3)
    inputs = {
        "data_bytes": [torch.zeros(4, layout.hidden, dtype=torch.uint8)],
        "scale_bytes": [torch.zeros(4, layout.dispatch.scale_bytes, dtype=torch.uint8)],
        "topk_ids": [torch.zeros(4, layout.dispatch.topk, dtype=torch.int32)],
        "topk_weights": [torch.zeros(4, layout.dispatch.topk)],
        "weights": [w1],
        "weight_scales": [s1],
        "weight2": [w2],
        "weight_scales2": [s2],
        "shared_l1": shared_l1,
        "shared_l2": shared_l2,
    }
    launcher_inputs, packed = runner._prepare(inputs, 0, layout)
    assert isinstance(launcher_inputs, MegaMoEInputs)
    assert isinstance(packed, MegaMoEWeights)
    assert launcher_inputs.data_bytes is inputs["data_bytes"][0]
    assert launcher_inputs.topk_weights is inputs["topk_weights"][0]
    assert len(list(packed.named_tensors())) == len(ROUTED_NAMES) + len(SHARED_WEIGHT_NAMES)


def test_cli_defaults():
    args = runner.build_parser().parse_args([])
    assert set(vars(args)) == CLI_DESTS
    assert (args.tokens, args.hidden, args.intermediate, args.experts_per_rank, args.topk) == (513, 576, 384, 3, 2)
    assert (args.num_shared_experts, args.pattern, args.seed, args.epoch) == (
        0,
        "balanced",
        runner.reference.DEFAULT_SEED,
        0x81,
    )
    assert (args.clamp_limit, args.block_num, args.device, args.heap_size, args.world_size) == (
        FLOAT32_MAX,
        -1,
        0,
        DEFAULT_HEAP_SIZE,
        2,
    )
    assert (args.max_output, args.m_groups_per_wave, args.repeat) == (None, None, 2)
    assert (args.input_dtype, args.capacity, args.ranks_per_node, args.compile_only) == ("fp8", None, 0, False)
    assert (args.skip_golden, args.iters, args.warmup) == (False, 0, 5)
    assert (args.force_recompile, args.dump_tlair) == (False, False)
    assert Path(args.cache_dir) == runner.DEFAULT_CACHE_DIR
    assert runner.build_parser().parse_args(["--epoch", "0x90"]).epoch == 0x90


def test_run_dispatches_by_mode(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    calls = []
    monkeypatch.setattr(runner, "get_block_num", lambda block_num, device: 24)
    monkeypatch.setattr(runner, "run_validation", lambda args, layout: calls.append(("check", layout)) or 0)
    monkeypatch.setattr(runner, "run_benchmark", lambda args, layout: calls.append(("perf", layout)) or 0)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert runner.run(runner.build_parser().parse_args([])) == 0
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "5")
    assert runner.run(runner.build_parser().parse_args(["--iters", "30", "--tokens", "16"])) == 0
    assert [mode for mode, _ in calls] == ["check", "perf"]
    assert (calls[0][1].world, calls[0][1].aiv_jobs, calls[0][1].debug_intermediates) == (1, 48, False)
    assert (calls[1][1].world, calls[1][1].aiv_jobs, calls[1][1].tokens) == (8, 48, 16)

    exported = []

    def dump(kernel, layout, workers, epoch):
        exported.append((kernel, layout, workers))
        return "IR"

    monkeypatch.setattr(runner, "dump_tlair", dump)
    assert runner.run(runner.build_parser().parse_args(["--dump-tlair", "--num-shared-experts", "1"])) == 0
    assert exported[0][0] is runner.mega_moe
    assert (exported[0][1].world, exported[0][1].aiv_jobs, exported[0][2]) == (2, 6, 3)
    assert capsys.readouterr().out == "IR\n"
    assert runner.run(runner.build_parser().parse_args(["--dump-tlair", "--block-num", "5"])) == 0
    assert exported[1][0] is runner.mega_moe
    assert (exported[1][1].world, exported[1][1].aiv_jobs, exported[1][2]) == (2, 10, 5)

    def compile_only(kernel, *params, **kwargs):
        assert kernel is runner.mega_moe
        assert params[-2].capacity == 1024 and params[-2].ranks_per_node == 1
        assert kwargs["force_recompile"]
        return SimpleNamespace(kernel_binary_path="test.o")

    monkeypatch.setattr(runner, "compile_kernel", compile_only)
    args = runner.build_parser().parse_args(
        ["--compile-only", "--input-dtype", "fp8", "--capacity", "1024", "--ranks-per-node", "1", "--force-recompile"]
    )
    assert runner.run(args) == 0
    assert capsys.readouterr().out == "IR\ntest.o\n"


@pytest.mark.parametrize("arguments", [["--seed", "-1"], ["--repeat", "0"], ["--iters", "-1"], ["--warmup", "-1"]])
def test_main_rejects_invalid_counts(monkeypatch, arguments):
    monkeypatch.setattr("sys.argv", ["mega_moe", *arguments])
    with pytest.raises(SystemExit) as stop:
        runner.main()
    assert stop.value.code == 2


def test_main_reports_launch_errors_as_usage_errors(monkeypatch):
    def fail(args):
        raise ValueError("block-num must be 1..24 or -1")

    monkeypatch.setattr(runner, "run", fail)
    monkeypatch.setattr("sys.argv", ["mega_moe", "--block-num", "25"])
    with pytest.raises(SystemExit) as stop:
        runner.main()
    assert stop.value.code == 2


def _fake_device_run(state, monkeypatch):
    """用只记录调用顺序的 launcher 替换 MegaMoELauncher，并去掉设备同步。

    进程组随 launcher 关闭而销毁，所以 ``barrier`` 在 launcher 关闭后调用时失败。
    """
    import torch.distributed as dist

    class FakeLauncher:
        workers = WORKERS
        tensors = {"output": torch.zeros(516, 576, dtype=torch.bfloat16)}

        def __init__(self, layout, **kwargs):
            state["launcher"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            state["events"].append("close")

        def reset_workspace(self):
            state["events"].append("reset")

        def set_inputs(self, inputs):
            state["events"].append("inputs")

        def set_weights(self, weights):
            state["events"].append("weights")

        def launch(self):
            state["events"].append("launch")

    def barrier():
        assert "close" not in state["events"], "dist.barrier() was called after the launcher closed its process group"
        state["events"].append("barrier")

    monkeypatch.setattr(runner, "MegaMoELauncher", FakeLauncher)
    monkeypatch.setattr(runner, "_prepare", lambda inputs, index, layout: (None, None))
    monkeypatch.setattr(runner.reference, "make_inputs", lambda layout, *args, **kwargs: {})
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(dist, "barrier", barrier)
    monkeypatch.setattr(
        dist, "all_gather_object", lambda objects, value: objects.__setitem__(slice(None), [value] * len(objects))
    )


def test_run_validation_synchronises_ranks_inside_the_launcher_lifetime(monkeypatch, capsys):
    state = {"events": []}
    _fake_device_run(state, monkeypatch)
    args = runner.build_parser().parse_args(["--skip-golden", "--epoch", "0x90", "--device", "3"])
    assert runner.run_validation(args, _layout()) == 0
    assert state["events"] == (
        ["inputs", "weights", "launch", "barrier"]
        + ["reset", "inputs", "weights", "barrier", "launch", "barrier"]
        + ["close"]
    )
    # rank_sync 的初值带着首次 launch 的 epoch。
    assert state["launcher"]["initial_epoch"] == 0x90
    assert state["launcher"]["device"] == 3
    assert state["launcher"]["block_num"] == args.block_num
    assert "rank=0 passed=True" in capsys.readouterr().out


def test_run_benchmark_reports_the_timing_of_the_production_layout(monkeypatch, capsys):
    state = {"events": []}
    _fake_device_run(state, monkeypatch)
    calls = []

    def fake_benchmark(launch, iterations, *, warmup):
        calls.append((iterations, warmup))
        for _ in range(warmup + iterations):
            launch()
        return dict(recorded_rounds=30, rounds=15, mean_us=870.5, rank_max_mean_us=873.5, min_us=869.0, max_us=880.0)

    monkeypatch.setattr(runner, "benchmark", fake_benchmark)
    args = runner.build_parser().parse_args(["--iters", "30", "--warmup", "5", "--epoch", "0x95", "--device", "4"])
    layout = _layout()
    assert runner.run_benchmark(args, layout) == 0
    assert calls == [(30, 5)]
    assert state["events"] == ["inputs", "weights", "launch"] + ["launch"] * 35 + ["close"]
    assert state["launcher"]["initial_epoch"] == 0x95
    assert state["launcher"]["device"] == 4
    assert layout.debug_intermediates is False
    out = capsys.readouterr().out
    assert "mode=perf tokens=513 shared_experts=0 pattern=balanced aic_groups=3 warmup=5 iters=30 rounds=15/30" in out
    assert "rank_max_mean_us=873.5 mean_us=870.5 min_us=869.0 max_us=880.0 output_finite=True" in out


def test_get_block_num_checks_against_the_device(monkeypatch):
    properties = SimpleNamespace(cube_core_num=24)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_properties=lambda device: properties), raising=False)
    assert get_block_num(-1, 3) == 24
    assert get_block_num(1, 3) == 1
    assert get_block_num(24) == 24
    for invalid in (0, -2, 25, True):
        with pytest.raises(ValueError):
            get_block_num(invalid)


def test_launcher_waits_for_rank_workspace_initialization_once(monkeypatch):
    import torch.distributed as dist

    events = []
    launcher = object.__new__(MegaMoELauncher)
    launcher._grouped = True
    launcher._launched = False
    launcher._device = 4
    launcher.workers = WORKERS
    monkeypatch.setattr(launcher, "compile", lambda: lambda *args, **kwargs: events.append("launch"))
    monkeypatch.setattr(launcher, "kernel_args", lambda: ())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda device: events.append(device)), raising=False)
    monkeypatch.setattr(dist, "barrier", lambda: events.append("barrier"))

    launcher.launch()
    launcher.launch()

    assert events == [4, "barrier", "launch", "launch"]


def test_combine_checks_exact_transfer_even_within_cpu_tolerance():
    cpu_expected = torch.tensor([[1.0], [OUTPUT_SENTINEL]], dtype=torch.bfloat16)
    actual = cpu_expected.clone()
    actual[0] = 1.125

    checks.check_combine(actual, cpu_expected, actual.clone(), active_rows=1)
    with pytest.raises(AssertionError, match="Combine PUT mismatch"):
        checks.check_combine(actual, cpu_expected, cpu_expected, active_rows=1)


@pytest.mark.parametrize("local_error", [False, True])
def test_validation_reports_peer_and_local_failures_together(monkeypatch, local_error):
    import torch.distributed as dist

    layout = _layout(tokens=1)
    tensors = workspace.initial_workspace(layout, WORKERS)
    tensors["expert_counts"][:, : layout.experts_per_rank].zero_()
    tensors["output"][: layout.tokens].zero_()
    tensors.update({name: torch.zeros(shape, dtype=dtype) for name, (shape, dtype) in operand_specs(layout).items()})
    inputs = {name: [tensors[name]] for name in OPERAND_NAMES}
    launcher = SimpleNamespace(tensors=tensors, workers=WORKERS)
    packed = MegaMoEWeights(*(tensors[name] for name in ROUTED_NAMES))
    events = []

    def all_gather(outputs, value):
        if isinstance(value, dict):
            events.append("stages")
            assert value["expert_rows"] == [0] * layout.experts_per_rank
            assert "prefix" not in value
            outputs[:] = [value, value]
        else:
            events.append("errors")
            if local_error:
                assert "rank=0 iteration=0: IndexError: invalid metadata" in value[0]
            else:
                assert value == []
            outputs[:] = [value, ["rank=1 iteration=0: simulated mismatch"]]

    monkeypatch.setattr(dist, "all_gather_object", all_gather)
    gold = {**tensors, "expert_rows": [0] * layout.experts_per_rank, "ready": tensors["dispatch_ready"]}
    monkeypatch.setattr(runner.reference, "reference_all", lambda *_: [gold])

    def stage_reference(*_):
        if local_error:
            raise IndexError("invalid metadata")
        return [gold]

    monkeypatch.setattr(runner.combine_reference, "reference_gmm2_combine", stage_reference)

    with pytest.raises(AssertionError, match="rank=1 iteration=0: simulated mismatch"):
        runner._check(layout, launcher, 0, 0, 0x81, inputs, packed, True)
    assert events == ["stages", "errors"]
