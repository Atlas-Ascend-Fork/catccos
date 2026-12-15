# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MegaMoE 性能测试的离线部分：profiler 文本导出的读取、多 rank 汇总和计时流程。"""

import csv
from pathlib import Path
import shutil
import statistics
from types import SimpleNamespace

import pytest

from examples.mega_moe.host import benchmark

# torch_npu.profiler 文本导出中与计时相关的列。
HEADER = ["Device_id", "Stream ID", "Start Time(us)", "Duration(us)", "Name", "Type", "Task Type", "Kernel Name"]
AIC = "mega_moe_mix_aic"
AIV = "mega_moe_mix_aiv"


def _write(path, rows):
    """写出一个 ``kernel_details*.csv``；``rows`` 为 ``(start_us, duration_us, kernel, task_type)``。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for start, duration, kernel, task_type in rows:
            writer.writerow([0, 3, start, duration, kernel, "MIX", task_type, kernel])


def test_read_kernel_launches_merges_aic_and_aiv_parts(tmp_path):
    # 一次 launch 的 AIC、AIV 两行分属不同文件，AIV 晚 0.4 us 开始、更晚结束；无关 kernel 不计入。
    aic = [(100.0 * index, 40.0, AIC, "AI_CORE") for index in range(4)]
    aiv = [(100.0 * index + 0.4, 45.0, AIV, "AI_VECTOR") for index in range(4)]
    _write(tmp_path / "PROF_1" / "kernel_details_1.csv", [(0.0, 900.0, "aclnnExp", "AI_VECTOR"), *aic])
    _write(tmp_path / "PROF_1" / "kernel_details_2.csv", [*aiv, (500.0, 3.0, "aclnnAdd", "AI_VECTOR")])
    launches = benchmark.read_kernel_launches(tmp_path, 4)
    assert [launch["start_us"] for launch in launches] == [0.0, 100.0, 200.0, 300.0]
    assert [launch["duration_us"] for launch in launches] == pytest.approx([45.4] * 4)
    assert [len(launch["parts"]) for launch in launches] == [2] * 4
    assert launches[0]["parts"] == [f"{AIC} MIX {AIC} AI_CORE", f"{AIV} MIX {AIV} AI_VECTOR"]


def test_read_kernel_launches_keeps_separate_launches_apart(tmp_path):
    _write(tmp_path / "kernel_details_1.csv", [(0.0, 5.0, AIC, "AI_CORE"), (10.0, 5.0, AIC, "AI_CORE")])
    launches = benchmark.read_kernel_launches(tmp_path, 2)
    assert [(launch["start_us"], launch["duration_us"]) for launch in launches] == [(0.0, 5.0), (10.0, 5.0)]


def test_read_kernel_launches_names_the_profiled_kernels_on_a_count_mismatch(tmp_path):
    _write(
        tmp_path / "kernel_details_1.csv",
        [(0.0, 5.0, AIC, "AI_CORE"), (20.0, 4.0, "aclnnExp", "AI_VECTOR")],
    )
    with pytest.raises(ValueError, match=r"expected 3 launches.*found 1 from 1 profiler rows.*aclnnExp"):
        benchmark.read_kernel_launches(tmp_path, 3)
    assert [len(launch["parts"]) for launch in benchmark.read_kernel_launches(tmp_path, 2, kernel_key=None)] == [1, 1]


def test_read_kernel_launches_rejects_invalid_timings(tmp_path):
    path = tmp_path / "kernel_details_1.csv"
    header = ",".join(HEADER) + "\n"
    path.write_text(header + "0,3,10,abc,mega_moe_mix_aic,MIX,AI_CORE,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid kernel profiler row"):
        benchmark.read_kernel_launches(tmp_path, 1)
    path.write_text(header + "0,3,10,0,mega_moe_mix_aic,MIX,AI_CORE,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite/nonpositive"):
        benchmark.read_kernel_launches(tmp_path, 1)
    with pytest.raises(ValueError, match="expected 1 launches"):
        benchmark.read_kernel_launches(tmp_path / "missing", 1)


def test_summarize_rounds_uses_the_tail_half_and_rank_extremes():
    per_rank = [[150.0 + 10 * round + rank for round in range(30)] for rank in range(8)]
    report = benchmark.summarize_rounds(per_rank)
    assert (report["recorded_rounds"], report["rounds"]) == (30, 15)
    # 每轮取最快的 rank 0 与最慢的 rank 7，再对后 15 轮求平均。
    assert report["mean_us"] == pytest.approx(statistics.mean(150.0 + 10 * round for round in range(15, 30)))
    assert report["rank_max_mean_us"] == pytest.approx(statistics.mean(157.0 + 10 * round for round in range(15, 30)))
    assert (report["mean_us"], report["rank_max_mean_us"]) == (pytest.approx(370.0), pytest.approx(377.0))
    assert (report["min_us"], report["max_us"]) == (300.0, 447.0)
    assert report["per_rank_rounds_us"][0] == per_rank[0][15:]
    assert report["per_rank_rounds_us"][7] == per_rank[7][15:]


def test_summarize_rounds_takes_the_last_ceil_half_of_odd_rounds():
    report = benchmark.summarize_rounds([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0]])
    assert (report["recorded_rounds"], report["rounds"]) == (5, 3)
    assert report["mean_us"] == pytest.approx(4.0)
    assert report["rank_max_mean_us"] == pytest.approx(5.0)
    assert report["per_rank_rounds_us"] == [[3.0, 4.0, 5.0], [4.0, 5.0, 6.0]]


@pytest.mark.parametrize(
    "per_rank",
    [
        [],
        [[]],
        [[1.0], [1.0, 2.0]],
        [[1.0, 0.0]],
        [[1.0, float("nan")]],
        [[1.0, float("inf")]],
    ],
)
def test_summarize_rounds_rejects_unusable_samples(per_rank):
    with pytest.raises(ValueError):
        benchmark.summarize_rounds(per_rank)


def test_gather_without_a_process_group_returns_the_local_samples():
    assert benchmark._gather([[1.0, 2.0]]) == [[1.0, 2.0]]


def _offline(monkeypatch, gather, synchronize):
    """去掉设备同步和进程组；``gather`` 把本 rank 的样本变成各 rank 的样本。"""
    import torch

    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=synchronize), raising=False)
    monkeypatch.setattr(benchmark, "_barrier", lambda: None)
    monkeypatch.setattr(benchmark, "_gather", gather)


def test_benchmark_profiles_after_warmup_and_removes_its_scratch_directory(monkeypatch):
    events = []
    profiles = []

    def gather(per_rank):
        return [per_rank[0], per_rank[0], [value + 2.0 for value in per_rank[0]]]

    def profile(call, iterations, output_dir):
        events.append("profile")
        profiles.append(Path(output_dir))
        return [100.0 + index for index in range(iterations)]

    _offline(monkeypatch, gather, synchronize=lambda: events.append("sync"))
    monkeypatch.setattr(benchmark, "_barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(benchmark, "profile_launches", profile)
    report = benchmark.benchmark(lambda: events.append("launch"), 8, warmup=3)
    assert events == ["launch"] * 3 + ["sync", "barrier", "profile"]
    assert not profiles[0].exists()
    assert (report["recorded_rounds"], report["rounds"]) == (8, 4)
    assert report["mean_us"] == pytest.approx(105.5)
    assert report["rank_max_mean_us"] == pytest.approx(107.5)


def test_benchmark_keeps_a_requested_directory_and_the_scratch_of_a_failed_run(tmp_path, monkeypatch, capsys):
    _offline(monkeypatch, lambda per_rank: per_rank, synchronize=lambda: None)
    monkeypatch.setattr(benchmark, "profile_launches", lambda call, iterations, output_dir: [1.0] * iterations)
    assert benchmark.benchmark(lambda: None, 2)["mean_us"] == 1.0
    requested = tmp_path / "rank_0"
    assert benchmark.benchmark(lambda: None, 2, output_dir=requested)["rounds"] == 1

    kept = []

    def fail(call, iterations, output_dir):
        kept.append(Path(output_dir))
        raise ValueError("expected 2 launches")

    monkeypatch.setattr(benchmark, "profile_launches", fail)
    try:
        with pytest.raises(ValueError, match="expected 2 launches"):
            benchmark.benchmark(lambda: None, 2)
        assert kept[0].is_dir()
        assert f"profiler output kept in {kept[0]}" in capsys.readouterr().out
        with pytest.raises(ValueError, match="expected 2 launches"):
            benchmark.benchmark(lambda: None, 2, output_dir=requested)
        assert "profiler output kept" not in capsys.readouterr().out
    finally:
        shutil.rmtree(kept[0], ignore_errors=True)


def test_benchmark_rejects_nonpositive_iterations():
    for iterations, warmup in ((0, 5), (-1, 5), (30, -1)):
        with pytest.raises(ValueError):
            benchmark.benchmark(lambda: None, iterations, warmup=warmup)
