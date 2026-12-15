# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""命令行入口：设备功能回归、仅启动冒烟、性能测试和离线 IR 导出。"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

from examples.mega_moe.constants import FLOAT32_MAX, OUTPUT_SENTINEL
from examples.mega_moe.host.benchmark import benchmark
from examples.mega_moe.host.layout import mega_moe_layout
from examples.mega_moe.host.launcher import DEFAULT_HEAP_SIZE, MegaMoEInputs, MegaMoELauncher, compile_kernel
from examples.mega_moe.host.offline import dump_tlair, fake_args, validate_launch
from examples.mega_moe.host.tensor_utils import get_block_num
from examples.mega_moe.host.weights import pack_weights
from examples.mega_moe.mega_moe import mega_moe
from examples.mega_moe.validation import checks, combine_reference, dispatch_reference, reference

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / "artifacts/deepep_mega_moe/fused-cache"


def build_parser() -> argparse.ArgumentParser:
    """命令行参数；默认值是最小可运行的形状，V4 Pro 形状见 README。"""
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_argument_group("model", "模型形状与路由")
    for name, default in (
        ("tokens", 513),
        ("hidden", 576),
        ("intermediate", 384),
        ("experts-per-rank", 3),
        ("num-shared-experts", 0),
        ("topk", 2),
    ):
        model.add_argument("--" + name, type=int, default=default)
    model.add_argument("--clamp-limit", type=float, default=FLOAT32_MAX, help="SwiGLU 限幅；默认不限幅")
    model.add_argument("--input-dtype", choices=("fp8",), default="fp8")
    model.add_argument(
        "--pattern", choices=("balanced", "random", "skewed"), default="balanced", help="路由模式；默认 balanced"
    )
    model.add_argument("--seed", type=int, default=reference.DEFAULT_SEED, help="输入与权重的随机种子")

    launch = parser.add_argument_group("launch", "启动")
    launch.add_argument("--block-num", type=int, default=-1, help="AIC group 数；-1 使用全部 cube core")
    launch.add_argument("--device", type=int, default=0, help="未设置 LOCAL_RANK 时使用的 NPU 设备号")
    launch.add_argument("--heap-size", type=int, default=DEFAULT_HEAP_SIZE, help="SHMEM 堆字节数")
    launch.add_argument(
        "--world-size", type=int, default=2, help="供离线导出或编译使用；上板时取 torchrun 的 WORLD_SIZE"
    )
    launch.add_argument("--capacity", type=int, help="每卡输入容量；默认等于 token 数")
    launch.add_argument("--ranks-per-node", type=int, default=0, help="每个节点的 rank 数；默认使用全部 rank")
    launch.add_argument("--max-output", type=int, help="本卡路由专家的输出行容量；默认容纳所有 token")
    launch.add_argument("--m-groups-per-wave", type=int, help="每个 wave 的路由 M256 块预算；默认由 policy 决定")

    check = parser.add_argument_group("check", "功能回归")
    check.add_argument("--repeat", type=int, default=2, help="使用不同输入重复 launch 并校验的次数")
    check.add_argument("--epoch", type=lambda value: int(value, 0), default=0x81, help="首次握手的 epoch，0x80..0xff")
    check.add_argument("--skip-golden", action="store_true", help="跳过 CPU 参考与精度校验，仅启动冒烟")

    perf = parser.add_argument_group("perf", "性能测试")
    perf.add_argument("--iters", type=int, default=0, help="采集的 launch 次数；大于 0 时进入性能测试并跳过精度校验")
    perf.add_argument("--warmup", type=int, default=5, help="性能测试在采集前的预热次数")

    compile_group = parser.add_argument_group("compile", "编译")
    compile_group.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="kernel 缓存目录；按 rank 分子目录")
    compile_group.add_argument("--force-recompile", action="store_true", help="忽略已有的 kernel 缓存")
    compile_group.add_argument("--dump-tlair", action="store_true", help="导出 TLA IR 后退出，不初始化 NPU")
    compile_group.add_argument("--compile-only", action="store_true", help="离线编译原生 kernel 并打印二进制路径")
    return parser


def _layout(args: argparse.Namespace, world: int, workers: int):
    return mega_moe_layout(
        world=world,
        tokens=args.tokens,
        hidden=args.hidden,
        intermediate=args.intermediate,
        experts_per_rank=args.experts_per_rank,
        topk=args.topk,
        workers=workers,
        num_shared_experts=args.num_shared_experts,
        clamp_limit=args.clamp_limit,
        capacity=args.capacity,
        max_output=args.max_output,
        m_groups_per_wave=args.m_groups_per_wave,
        ranks_per_node=args.ranks_per_node,
    )


def run(args: argparse.Namespace) -> int:
    """按参数分派到离线导出、性能测试或功能回归；通过时返回 0。"""
    if args.dump_tlair or args.compile_only:
        # 离线入口不读取 torchrun 的环境变量。
        workers = 3 if args.block_num == -1 else args.block_num
        validate_launch(workers, args.epoch)
        layout = _layout(args, args.world_size, workers)
        if args.dump_tlair:
            print(dump_tlair(mega_moe, layout, workers, args.epoch))
        else:
            artifact = compile_kernel(
                mega_moe,
                *fake_args(layout, workers, args.epoch),
                cache_dir=args.cache_dir,
                force_recompile=args.force_recompile,
            )
            print(artifact.kernel_binary_path)
        return 0
    import torch_npu  # noqa: F401

    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = int(os.environ.get("LOCAL_RANK", str(args.device)))
    workers = get_block_num(args.block_num, device)
    validate_launch(workers, args.epoch)
    layout = _layout(args, world, workers)
    if args.iters > 0:
        return run_benchmark(args, layout)
    return run_validation(args, layout)


def _prepare(inputs, index, layout):
    """取出 ``index`` 对应 rank 的输入，并打包该 rank 的权重。"""
    launcher_inputs = MegaMoEInputs(
        inputs["data_bytes"][index],
        inputs["scale_bytes"][index],
        inputs["topk_ids"][index],
        inputs["topk_weights"][index],
    )
    packed = pack_weights(
        layout,
        inputs["weights"][index],
        inputs["weight_scales"][index],
        inputs["weight2"][index],
        inputs["weight_scales2"][index],
        inputs.get("shared_l1"),
        inputs.get("shared_l2"),
    )
    return launcher_inputs, packed


def _check_rank_config(args, world):
    if world > 1:
        import torch.distributed as dist

        configs = [None] * world
        dist.all_gather_object(
            configs, (args.repeat, args.seed, args.pattern, args.skip_golden, args.iters, args.warmup)
        )
        if any(config != configs[0] for config in configs):
            raise ValueError("all ranks must use the same validation and benchmark options")


def run_validation(args: argparse.Namespace, layout) -> int:
    """设备功能回归：每次 launch 后与独立的 CPU 参考逐阶段比对；``--skip-golden`` 时只做启动冒烟。"""
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", "0"))
    grouped = layout.world > 1
    check_golden = not args.skip_golden
    if check_golden:
        # 功能回归导出 BF16 诊断输出；冒烟和性能测试使用生产布局。
        layout = replace(layout, debug_intermediates=True)
    with MegaMoELauncher(
        layout,
        block_num=args.block_num,
        heap_size=args.heap_size,
        cache_dir=args.cache_dir,
        force_recompile=args.force_recompile,
        device=args.device,
        initial_epoch=args.epoch,
    ) as launcher:
        workers = launcher.workers
        _check_rank_config(args, layout.world)
        bad_ratio = 0.0
        for iteration in range(args.repeat):
            epoch = 0x80 | ((args.epoch - 0x80 + 2 * iteration) & 127)
            # CPU 参考需要每个 rank 的权重和路由；冒烟只需要本卡的输入。
            inputs = reference.make_inputs(
                layout, iteration, args.seed, args.pattern, ranks=None if check_golden else [rank]
            )
            launcher_inputs, packed = _prepare(inputs, rank if check_golden else 0, layout)
            if iteration:
                launcher.reset_workspace()
            launcher.set_inputs(launcher_inputs)
            launcher.set_weights(packed)
            if check_golden:
                launcher.poison_sentinels()
            if grouped and iteration:
                torch.npu.synchronize()
                dist.barrier()
            launcher.launch()
            torch.npu.synchronize()
            if grouped:
                # 所有 rank 的 launch 都返回后，才能再次改写对称窗口或关闭 SHMEM。
                dist.barrier()
            if check_golden:
                bad_ratio = max(bad_ratio, _check(layout, launcher, rank, iteration, epoch, inputs, packed, grouped))
            # 下一轮生成全量权重前释放本轮的 CPU 输入及其打包副本。
            del inputs, launcher_inputs, packed
        print(
            f"rank={rank} passed=True launches=1 input={args.input_dtype} tokens={layout.tokens} "
            f"shared_experts={layout.num_shared_experts} gmm2_lag={layout.gmm2_lag} aic_groups={workers} "
            f"repeat={args.repeat}" + (f" mixed_bad_ratio={bad_ratio:.6f}" if check_golden else " golden=skipped"),
            flush=True,
        )
    return 0


def _check(layout, launcher, rank, iteration, epoch, inputs, packed, grouped) -> float:
    """一次 launch 的全部校验；返回末级输出相对 CPU 参考的超差元素占比。"""
    import torch
    import torch.distributed as dist

    # 这些汇总都在唯一一次设备 launch 之后，仅用于结果验证与安全复用窗口。
    actual = {name: value.cpu() for name, value in launcher.tensors.items()}
    stages = {name: actual[name] for name in ("activation", "metadata", "gmm2_output")}
    stages["expert_rows"] = actual["expert_counts"][0, : layout.experts_per_rank].tolist()
    all_actual = [None] * layout.world
    if grouped:
        dist.all_gather_object(all_actual, stages)
    else:
        all_actual[0] = stages
    errors = []
    bad_ratio = 0.0
    try:
        gold = reference.reference_all(inputs, layout, launcher.workers, epoch)[rank]
        checks.check_pack(
            actual,
            gold,
            {
                "data_bytes": inputs["data_bytes"][rank],
                "scale_bytes": inputs["scale_bytes"][rank],
            },
            layout,
        )
        checks.check_routes(actual, gold, inputs["topk_ids"][rank].reshape(-1))
        checks.check_count_prefix(actual, gold)
        checks.check_dispatch(actual, gold)
        checks.check_gmm1(actual, gold, {"weights": packed.weights, "weight_scales": packed.weight_scales})
        # 使用实际的 GMM1 输出，隔离 CPU 与设备的 GEMM 舍入差异。
        active_rows = sum(gold["expert_rows"])
        swiglu_gold = dispatch_reference.reference_swiglu_from_interleaved(actual["gate_up"][:active_rows], layout)
        checks.check_swiglu(actual, gold, swiglu_gold)
        del swiglu_gold
        if layout.num_shared_experts:
            checks.check_end_to_end_output(actual["shared_result"], gold["shared_result"])
        expected_output = gold["output"][: layout.tokens]
        del gold
        # 用设备激活单独检查量化字节和 GMM2，便于定位阶段误差。
        stage_gold = combine_reference.reference_gmm2_combine(
            all_actual,
            inputs["weight2"],
            inputs["weight_scales2"],
            layout,
            launcher.workers,
        )[rank]
        checks.check_mxfp8_quant(actual, stage_gold)
        checks.check_gmm2(actual, stage_gold, {"weight2": packed.weight2, "weight_scales2": packed.weight_scales2})
        # 传输单独逐位检查，裁剪掉的槽必须保持零，额外三行保留哨兵。
        active_slots = layout.tokens * layout.topk
        transfer_gold = torch.zeros_like(actual["expanded"])
        transfer_gold[active_slots:].fill_(OUTPUT_SENTINEL)
        for pe_result in all_actual:
            rows = sum(pe_result["expert_rows"])
            for row in range(rows):
                dest, token, slot = pe_result["metadata"][row, :3].tolist()
                if dest == rank:
                    transfer_gold[token * layout.topk + slot] = pe_result["gmm2_output"][row]
        checks.check_combine(actual["expanded"], stage_gold["expanded"], transfer_gold, active_slots)
        del stage_gold, transfer_gold
        # 使用实际接收值，单独检查 Unpermute 的 FP32 槽顺序和 BF16 舍入。
        rank_topk_weights = inputs["topk_weights"][rank]
        unpermute_gold = combine_reference.reference_unpermute(
            actual["expanded"], rank_topk_weights, layout.combine, actual.get("shared_result")
        )
        checks.check_unpermute(actual, unpermute_gold, rank_topk_weights)
        del unpermute_gold
        output = actual["output"][: layout.tokens]
        bad_ratio = checks.check_end_to_end_output(output, expected_output)
    except Exception as error:
        # 先让所有 rank 进入相同的错误汇总，再一起退出，保留原始错误信息。
        errors.append(f"rank={rank} iteration={iteration}: {type(error).__name__}: {error}")
    if grouped:
        failures = [None] * layout.world
        dist.all_gather_object(failures, errors)
        errors = [error for group in failures for error in group]
    if errors:
        raise AssertionError("; ".join(errors))
    return bad_ratio


def run_benchmark(args: argparse.Namespace, layout) -> int:
    """性能测试：按 README 的方法采集融合 kernel 耗时；退出码 0 仅表示测试执行成功。"""
    import torch

    rank = int(os.environ.get("RANK", "0"))
    with MegaMoELauncher(
        layout,
        block_num=args.block_num,
        heap_size=args.heap_size,
        cache_dir=args.cache_dir,
        force_recompile=args.force_recompile,
        device=args.device,
        initial_epoch=args.epoch,
    ) as launcher:
        _check_rank_config(args, layout.world)
        workers = launcher.workers
        inputs = reference.make_inputs(layout, 0, args.seed, args.pattern, ranks=[rank])
        launcher_inputs, packed = _prepare(inputs, 0, layout)
        launcher.set_inputs(launcher_inputs)
        launcher.set_weights(packed)
        launcher.launch()
        torch.npu.synchronize()
        finite = bool(torch.isfinite(launcher.tensors["output"][: layout.tokens].float()).all())
        report = benchmark(launcher.launch, args.iters, warmup=args.warmup)
    print(
        f"rank={rank} passed=True mode=perf tokens={layout.tokens} shared_experts={layout.num_shared_experts} "
        f"pattern={args.pattern} aic_groups={workers} warmup={args.warmup} iters={args.iters} "
        f"rounds={report['rounds']}/{report['recorded_rounds']} "
        f"rank_max_mean_us={report['rank_max_mean_us']:.1f} mean_us={report['mean_us']:.1f} "
        f"min_us={report['min_us']:.1f} max_us={report['max_us']:.1f} output_finite={finite}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.repeat <= 0:
        parser.error("repeat must be positive")
    if args.iters < 0 or args.warmup < 0:
        parser.error("--iters and --warmup must be nonnegative")
    try:
        return run(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
