# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""README 的 EP8 计时方法：用 NPU profiler 采集连续 launch 的融合 kernel 耗时，再按轮取各 rank 的最大值。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
import statistics
import tempfile

# profiler 中的 mega_moe（含 AIC、AIV 分项）在去掉下划线后包含它。
KERNEL_KEY = "megamoe"
ALIGNMENT_SHAPE = (8192, 8192)
ALIGNMENT_REPEATS = 128


def _read_rows(directory, kernel_key) -> list:
    """读取 profiler 文本导出中名称匹配 ``kernel_key`` 的行；``kernel_key`` 为 ``None`` 时读取全部。"""
    rows = []
    paths = sorted(Path(directory).rglob("kernel_details*.csv"))
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for index, raw in enumerate(csv.DictReader(stream)):
                row = {key.strip(): value for key, value in raw.items() if key is not None}
                label = " ".join(row.get(key, "") for key in ("Name", "Type", "Kernel Name", "Task Type"))
                if kernel_key and kernel_key not in label.replace("_", "").lower():
                    continue
                try:
                    start, duration = float(row["Start Time(us)"]), float(row["Duration(us)"])
                except (KeyError, ValueError) as error:
                    raise ValueError(f"Invalid kernel profiler row {path}:{index + 2}: {row}") from error
                if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Non-finite/nonpositive kernel timing: {path}:{index + 2}")
                rows.append((start, duration, label.strip()))
    rows.sort()
    return rows


def read_kernel_launches(directory, iterations: int, kernel_key: str | None = KERNEL_KEY) -> list[dict]:
    """从 profiler 的文本导出里读出 ``iterations`` 次连续 launch 的 ``(start_us, duration_us, parts)``。

    名称匹配 ``kernel_key``（忽略下划线）的行按开始时间排序；一次 launch 若被拆成 AIC、AIV 两行，
    取最早开始到最晚结束的跨度。stream 上的 launch 不会重叠，因此不会把两次 launch 合并。
    """
    rows = _read_rows(directory, kernel_key)
    launches = []
    for start, duration, label in rows:
        if launches and start < launches[-1]["end_us"] - 1.0:
            last = launches[-1]
            last["end_us"] = max(last["end_us"], start + duration)
            last["parts"].append(label)
        else:
            launches.append(dict(start_us=start, end_us=start + duration, parts=[label]))
    for launch in launches:
        launch["duration_us"] = launch["end_us"] - launch["start_us"]
    if len(launches) != iterations:
        # 列出 profile 里实际出现的 kernel，便于发现 kernel_key 写错或导出列格式变化。
        seen = sorted({label for _, _, label in _read_rows(directory, None)})
        raise ValueError(
            f"{directory}: expected {iterations} launches of a kernel matching '{kernel_key}', "
            f"found {len(launches)} from {len(rows)} profiler rows; distinct kernel labels: {seen[:24]}"
        )
    return launches


def summarize_rounds(per_rank: list[list[float]]) -> dict:
    """只取后 ceil(轮数 / 2) 轮；每轮取各 rank 的最小值和最大值，再分别求平均。"""
    if not per_rank or not per_rank[0] or any(len(row) != len(per_rank[0]) for row in per_rank):
        raise ValueError("Missing ranks or mismatched profiling rounds")
    if any(not 0 < value < float("inf") for row in per_rank for value in row):
        raise ValueError("Non-finite/nonpositive timing sample")
    recorded = len(per_rank[0])
    first = recorded // 2
    tail = [row[first:] for row in per_rank]
    fastest = [min(values) for values in zip(*tail)]
    slowest = [max(values) for values in zip(*tail)]
    return dict(
        recorded_rounds=recorded,
        rounds=len(fastest),
        mean_us=statistics.mean(fastest),
        rank_max_mean_us=statistics.mean(slowest),
        min_us=min(fastest),
        max_us=max(slowest),
        per_rank_rounds_us=tail,
    )


def _barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _gather(per_rank: list[list[float]]) -> list[list[float]]:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return per_rank
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, per_rank[0])
    return gathered


def profile_launches(call, iterations: int, output_dir) -> list[float]:
    """在 profiler 下连续 launch ``iterations`` 次，返回本 rank 每次 launch 的融合 kernel 耗时（微秒）。"""
    import torch
    import torch_npu

    profiler = torch_npu.profiler
    prefix = torch.zeros(ALIGNMENT_SHAPE, dtype=torch.float32, device="npu")
    torch.exp(prefix, out=prefix)  # Exp 的惰性初始化留在采集之外。
    torch.npu.synchronize()
    _barrier()
    experimental = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        profiler_level=profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(output_dir)),
        profile_memory=True,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental,
    ) as prof:
        torch.npu.synchronize()
        _barrier()
        # 大 tensor 上的 exp 让设备队列保持忙碌，host 可以不等同步地把所有 launch 排入队列。
        for _ in range(ALIGNMENT_REPEATS):
            torch.exp(prefix, out=prefix)
        for _ in range(iterations):
            call()
        torch.npu.synchronize()
        prof.step()
    return [launch["duration_us"] for launch in read_kernel_launches(output_dir, iterations)]


def benchmark(launch, iterations: int, *, warmup: int = 5, output_dir=None) -> dict:
    """单次采集的 ``rank_max_mean_us`` 是保留轮次中各轮最慢 rank 耗时的均值。

    README 的 EP8 表格汇总两次采集的样本，报告 p50 和 p95。

    ``output_dir`` 是本 rank 的 profiler 导出目录，必须不存在或为空；缺省时使用临时目录并在成功后删除。
    """
    import torch

    if iterations <= 0 or warmup < 0:
        raise ValueError("iterations must be positive and warmup nonnegative")
    for _ in range(warmup):
        launch()
    torch.npu.synchronize()
    _barrier()
    scratch = output_dir is None
    output_dir = Path(tempfile.mkdtemp(prefix="mega_moe_profiler_")) if scratch else Path(output_dir)
    try:
        durations = profile_launches(launch, iterations, output_dir)
    except (OSError, ValueError):
        if scratch:
            print(f"profiler output kept in {output_dir}", flush=True)
        raise
    if scratch:
        shutil.rmtree(output_dir, ignore_errors=True)
    return summarize_rounds(_gather([durations]))
