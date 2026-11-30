# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""单次 launch 的设备回归、离线 IR 导出和原生编译入口。"""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from examples.mega_moe import mega_moe as example
from examples.mega_moe.constants import FLOAT32_MAX
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import combine_reference, reference
from examples.mega_moe.validation import frontend as upstream
from examples.mega_moe.validation.backend import check_outputs as check_second
from examples.mega_moe.weights import prepare_gmm1_weights


def run(args, layout):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    # 功能回归保留 BF16 诊断输出；benchmark 默认关闭诊断输出。
    layout = replace(layout, debug_intermediates=True)

    rank, world = int(os.environ.get("RANK", "0")), layout.dispatch.world
    device = int(os.environ.get("LOCAL_RANK", str(args.device)))
    torch.npu.set_device(device)
    available = int(torch.npu.get_device_properties(device).cube_core_num)
    workers = available if args.block_num == -1 else args.block_num
    if not 1 <= workers <= available:
        raise ValueError(f"block-num must be 1..{available} or -1")
    if args.m_groups_per_wave is None:
        budget = upstream.schedule.default_m_groups_per_wave(
            layout.dispatch.hidden, layout.intermediate, workers, layout.tokens
        )
        layout = replace(layout, m_groups_per_wave=budget)
    layout = replace(layout, aiv_jobs=workers * 2)
    runtime, grouped = None, False
    try:
        if world > 1:
            dist.init_process_group("gloo")
            grouped = True
            configs = [None] * world
            dist.all_gather_object(
                configs,
                (layout, workers, args.repeat, args.seed, args.pattern, args.epoch),
            )
            if any(config != configs[0] for config in configs):
                raise ValueError("all ranks must use the same configuration")
        upstream.tla_dist.distributed.configure_store_tls(False, "")
        uid = upstream.tla_dist.distributed.get_unique_id() if rank == 0 else None
        if grouped:
            objects = [uid]
            dist.broadcast_object_list(objects, src=0)
            uid = objects[0]
        runtime = upstream.tla_dist.distributed.ShmemRuntime(uid, rank, world, args.heap_size, device).initialize()
        initial = reference.initial_workspace(layout, workers, args.epoch)
        # 所有 rank 使用相同顺序、shape 和 dtype 分配五个对称窗口。
        symmetric = {
            name: runtime.symmetric_tensor(tuple(initial[name].shape), initial[name].dtype)
            for name in ("packed", "routes", "counts", "expanded", "rank_sync")
        }
        artifact = None
        for iteration in range(args.repeat):
            epoch = 0x80 | ((args.epoch - 0x80 + 2 * iteration) & 127)
            inputs = reference.make_inputs(layout, iteration, args.seed, args.pattern)
            raw = {
                name: inputs[name][rank]
                for name in (
                    "x_bytes",
                    "scale_bytes",
                    "topk_ids",
                    "weight2",
                    "weight_scales2",
                    "topk_weights",
                )
            }
            raw["topk_ids"] = raw["topk_ids"].reshape(1, -1)
            w1, s1 = prepare_gmm1_weights(inputs["weights"][rank], inputs["weight_scales"][rank], layout)
            raw.update(weights=w1, weight_scales=s1)
            npu = {}
            for name, value in {**initial, **raw}.items():
                if name in symmetric:
                    npu[name] = symmetric[name]
                    if iteration == 0 or name not in ("rank_sync", "counts"):
                        npu[name].copy_(value)
                else:
                    npu[name] = value.to("npu")
            npu["count_ready"].fill_(17)
            npu["gmm1_ready"][:workers].fill_(17)
            for name in (
                "dispatch_ready",
                "activation_ready",
                "quant_ready",
                "gmm2_ready",
            ):
                npu[name][
                    : layout.dispatch.experts_per_rank,
                    : layout.dispatch.ready_tiles * layout.dispatch.ready_words,
                ].fill_(17)
            if layout.dispatch.max_output < world * layout.tokens * min(
                layout.dispatch.topk, layout.dispatch.experts_per_rank
            ):
                npu["expanded"][: layout.tokens * layout.dispatch.topk].fill_(17)
            views = [
                upstream._to_tla(npu[name].view(torch.int32) if name == "packed" else npu[name])
                for name in example.TENSOR_NAMES
            ]
            if artifact is None:
                artifact = upstream.tla_dist.compile(
                    example.mega_moe,
                    *views,
                    upstream.tla.Int32(rank),
                    layout,
                    arch_scope="aic.c310",
                    cache_dir=str(Path(args.cache_dir) / f"rank_{rank}"),
                    force_recompile=args.force_recompile,
                    **example.COMPILE_OPTIONS,
                )
            torch.npu.synchronize()
            if grouped:
                dist.barrier()
            artifact(
                *views,
                upstream.tla.Int32(rank),
                layout,
                block_num=workers,
            )
            torch.npu.synchronize()
            actual = {name: value.cpu() for name, value in npu.items()}
            # 这些汇总都在唯一一次设备 launch 之后，仅用于结果验证与安全复用窗口。
            all_actual = [None] * world
            if grouped:
                dist.all_gather_object(all_actual, actual)
            else:
                all_actual[0] = actual
            first_inputs = {
                "x_bytes": raw["x_bytes"],
                "scale_bytes": raw["scale_bytes"],
                "weights": w1,
                "weight_scales": s1,
                "topk_ids": raw["topk_ids"],
            }
            errors = []
            try:
                gold = reference.reference_all(inputs, layout, workers, epoch)[rank]
                upstream._check_outputs(actual, gold, first_inputs, layout)
                expected_output = gold["output"][: layout.tokens]
                del gold
                # 用设备激活单独检查量化字节和 GMM2，便于定位阶段误差。
                stage_gold = combine_reference.reference_gmm2_combine(
                    all_actual,
                    inputs["weight2"],
                    inputs["weight_scales2"],
                    inputs["topk_weights"],
                    layout,
                    workers,
                )[rank]
                second_actual = {
                    **actual,
                    "weights": actual["weight2"],
                    "weight_scales": actual["weight_scales2"],
                }
                check_second(
                    second_actual,
                    stage_gold,
                    {
                        "weights": inputs["weight2"][rank],
                        "weight_scales": inputs["weight_scales2"][rank],
                        "topk_weights": inputs["topk_weights"][rank],
                    },
                    layout,
                )
                # 传输单独逐位检查，裁剪掉的槽必须保持零，额外三行保留哨兵。
                expected = initial["expanded"].clone()
                for peer in all_actual:
                    rows = sum(reference.downstream.expert_rows_from_prefix(peer["prefix"], layout))
                    for row in range(rows):
                        dest, token, slot = peer["metadata"][row, :3].tolist()
                        if dest == rank:
                            expected[token * layout.dispatch.topk + slot] = peer["gmm2_output"][row]
                if not torch.equal(actual["expanded"], expected):
                    raise AssertionError("Combine PUT mismatch")
                reference.check_end_to_end_output(actual["output"][: layout.tokens], expected_output)
            except (AssertionError, RuntimeError) as error:
                errors.append(f"rank={rank} iteration={iteration}: {error}")
            if grouped:
                failures = [None] * world
                dist.all_gather_object(failures, errors)
                errors = []
                for rank_errors in failures:
                    errors.extend(rank_errors)
            if errors:
                raise AssertionError("; ".join(errors))
        print(
            f"rank={rank} passed=True launches=1 input=fp8 "
            f"tokens={layout.tokens} gmm2_lag={layout.gmm2_lag} aic_groups={workers} repeat={args.repeat}",
            flush=True,
        )
        if grouped:
            dist.barrier()
        return 0
    finally:
        try:
            if runtime is not None:
                torch.npu.synchronize()
                runtime.finalize()
        finally:
            if grouped:
                dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("tokens", 513),
        ("hidden", 576),
        ("intermediate", 384),
        ("experts-per-rank", 3),
        ("topk", 2),
        ("world-size", 2),
        ("block-num", -1),
        ("device", 0),
        ("repeat", 2),
        ("heap-size", 1 << 28),
        ("ranks-per-node", 0),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    for name in ("capacity", "max-output", "m-groups-per-wave"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--clamp-limit", type=float, default=FLOAT32_MAX)
    parser.add_argument("--epoch", type=lambda value: int(value, 0), default=0x81)
    parser.add_argument("--seed", type=int, default=reference.DEFAULT_SEED)
    parser.add_argument("--pattern", choices=("balanced", "random", "skewed"), default="balanced")
    parser.add_argument(
        "--cache-dir",
        default=str(Path(__file__).resolve().parents[3] / "artifacts/deepep_mega_moe/fused-cache"),
    )
    for name in ("force-recompile", "dump-tlair", "compile-only"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    world = args.world_size if args.dump_tlair or args.compile_only else int(os.environ.get("WORLD_SIZE", "1"))
    workers = 3 if args.block_num == -1 else args.block_num
    try:
        upstream._validate_launch(workers, args.epoch)
        if args.repeat <= 0:
            raise ValueError("repeat must be positive")
        budget = args.m_groups_per_wave
        if budget is None:
            budget = upstream.schedule.default_m_groups_per_wave(args.hidden, args.intermediate, workers, args.tokens)
        layout = FusedLayout(
            world=world,
            experts_per_rank=args.experts_per_rank,
            topk=args.topk,
            capacity=args.tokens + 3 if args.capacity is None else args.capacity,
            hidden=args.hidden,
            max_output=(world * args.tokens * args.topk if args.max_output is None else args.max_output),
            m_groups_per_wave=budget,
            ranks_per_node=args.ranks_per_node,
            intermediate=args.intermediate,
            tokens=args.tokens,
            clamp_limit=args.clamp_limit,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.dump_tlair:
        print(example.dump_tlair(layout, workers, args.epoch))
        return 0
    if args.compile_only:
        artifact = upstream.tla_dist.compile(
            example.mega_moe,
            *example._fake_args(layout, workers, args.epoch),
            arch_scope="aic.c310",
            cache_dir=args.cache_dir,
            force_recompile=args.force_recompile,
            **example.COMPILE_OPTIONS,
        )
        print(artifact.kernel_binary_path)
        return 0
    return run(args, layout)
