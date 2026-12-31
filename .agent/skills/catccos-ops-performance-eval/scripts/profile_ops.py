#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""性能剖析辅助工具，提供三个子命令：

- worker：按环境变量 RANK/WORLD_SIZE/LOCAL_RANK 启动单卡 msprof 采集，
  每个 rank 输出到独立的 rank_N 目录。
- parse：从各 rank 的 op_summary/kernel_details/task_time CSV 中提取
  目标 kernel 的耗时与硬件计数器（剔除 warmup），并标记每次迭代的最慢 rank。
- timeline：解析 AscendTimer 时间线 CSV，按 group 计算 AIC 与 AIV 区间并集及交叠周期。
"""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import shlex
import subprocess  # nosec B404
import sys


def worker(args):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 0 <= rank < world:
        raise ValueError("expected a worker command and a valid rank")
    output = args.root.resolve() / f"rank_{rank}"
    output.mkdir(parents=True, exist_ok=False)
    argv = [
        s.replace("{rank}", str(rank)).replace("{ranks}", str(world)).replace("{local}", str(local)) for s in command
    ]
    cmd = ["msprof", "--output=" + str(output), "--application=" + shlex.join(argv)]
    if args.metrics:
        cmd.append("--aic-metrics=" + args.metrics)
    print(shlex.join(cmd), flush=True)
    with (output / "msprof.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)  # nosec B603


def number(value):
    v = float(value.strip())
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"invalid profiler value: {value}")
    return v


def column(headers, names, required=True):
    for name in names:
        if name in headers:
            return headers[name]
    if required:
        raise ValueError(f"missing {names} in {list(headers.values())}")


def extract(path, kernel, name_column):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        headers = {
            re.sub(r"[\s_]+", "", h.lower().replace("µ", "u").replace("μ", "u")): h for h in table.fieldnames or []
        }
        name = name_column or column(headers, ["kernelname", "opname", "taskname", "name"])
        duration = column(headers, ["taskduration(us)", "duration(us)", "tasktime(us)"])
        start = column(headers, ["taskstarttime(us)", "starttime(us)", "taskstart(us)"], False)
        counters = [
            h
            for h in headers.values()
            if re.search(r"mac|cube|mte[123]|vector|vec_|fixpipe|scalar|^ai[cv]_(time|cycles)", h, re.I)
            and h not in (name, duration, start)
        ]
        rows = []
        for row in table:
            if not kernel.fullmatch(row[name].strip()):
                continue
            us = number(row[duration])
            if not us:
                raise ValueError(f"zero duration in {path}")
            metrics = {h: row[h].strip() for h in counters}
            rows.append((number(row[start]) if start else len(rows), row[name].strip(), us, metrics))
        if not start:
            print(f"{path}: using export order; check launch sequence", file=sys.stderr)
        return sorted(rows, key=lambda r: r[0])


def parse(args):
    if min(args.ranks, args.repeat) < 1 or args.warmup < 0:
        raise ValueError("invalid ranks, repeat or warmup")
    folders = {p.name for p in args.root.glob("rank_*") if p.is_dir()}
    if folders != {f"rank_{i}" for i in range(args.ranks)}:
        raise ValueError(f"unexpected rank directories: {sorted(folders)}")
    samples = []
    counters = set()
    names = set()
    for rank in range(args.ranks):
        folder = args.root / f"rank_{rank}"
        files = list(folder.rglob(args.pattern))
        if len(files) != 1:
            raise ValueError(f"{folder}: expected one {args.pattern}, found {files}")
        rows = extract(files[0], args.kernel, args.name_column)
        if len(rows) != args.warmup + args.repeat:
            raise ValueError(f"{files[0]}: matched {len(rows)}, expected {args.warmup + args.repeat}")
        names.update(row[1] for row in rows)
        for i, (_, name, us, values) in enumerate(rows[args.warmup :]):
            counters.update(values)
            samples.append(
                dict(case=args.case, variant=args.variant, iteration=i, rank=rank, us=us, kernel=name, **values)
            )
    if len(names) != 1:
        raise ValueError(f"matched different kernels: {names}")
    maxima = [0.0] * args.repeat
    for sample in samples:
        i = sample["iteration"]
        maxima[i] = max(maxima[i], sample["us"])
    for sample in samples:
        sample["slowest"] = int(sample["us"] == maxima[sample["iteration"]])
    fields = ["case", "variant", "iteration", "rank", "us", "kernel", "slowest"] + sorted(counters)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(samples)


def merge(intervals):
    spans = []
    for start, end in sorted(intervals):
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(end, spans[-1][1])
        else:
            spans.append([start, end])
    return spans


def length(intervals):
    return sum(b - a for a, b in merge(intervals))


def timeline(args):
    groups = {}
    seen = set()
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            kind = row["core_type"].strip()
            lane = (int(row["group_id"]), kind, int(row["sub_group_id"]))
            if lane in seen or kind not in ("AIC", "AIV"):
                raise ValueError(f"duplicate or unknown lane: {lane}")
            seen.add(lane)
            lanes = groups.setdefault(int(row["group_id"]), {"AIC": [], "AIV": []})
            pattern = args.compute if kind == "AIC" else args.comm
            for key, value in row.items():
                if not key.endswith("_start_cycle") or not pattern.fullmatch(key[:-12]):
                    continue
                a = int(value or 0)
                b = int(row[key[:-12] + "_end_cycle"] or 0)
                if a == b == 0:
                    continue
                if a <= 0 or b <= a:
                    raise ValueError(f"invalid {key}: {a}, {b}")
                lanes[kind].append((a, b))
    result = []
    for group, lanes in sorted(groups.items()):
        c, v = lanes["AIC"], lanes["AIV"]
        x, y = length(c), length(v)
        overlap = x + y - length(c + v)
        result.append([group, x, y, overlap, overlap / x if x else "", overlap / y if y else "", len(c), len(v)])
    if not any(r[1] for r in result) or not any(r[2] for r in result):
        raise ValueError("no matching AIC or AIV intervals; check timer names")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "group",
            "aic_cycles",
            "aiv_cycles",
            "overlap_cycles",
            "aic_covered",
            "aiv_covered",
            "aic_events",
            "aiv_events",
        ]
    )
    out.writerows(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("worker")
    run.set_defaults(func=worker)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--metrics")
    run.add_argument("command", nargs=argparse.REMAINDER)
    read = commands.add_parser("parse")
    read.set_defaults(func=parse)
    read.add_argument("--root", type=Path, required=True)
    read.add_argument("--output", type=Path, required=True)
    read.add_argument("--pattern", default="op_summary*.csv")
    read.add_argument("--name-column")
    read.add_argument("--kernel", type=re.compile, required=True)
    for flag in ("case", "variant", "ranks", "warmup", "repeat"):
        read.add_argument("--" + flag, required=True, type=str if flag in ("case", "variant") else int)
    trace = commands.add_parser("timeline")
    trace.set_defaults(func=timeline)
    trace.add_argument("csv", type=Path)
    trace.add_argument("--compute", type=re.compile, default=r"AIC_\d+")
    trace.add_argument("--comm", type=re.compile, default=r"AIV_\d+")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
