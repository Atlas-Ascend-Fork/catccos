#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""多卡时延汇总与版本对比工具。

功能：读取按 (case, variant, iteration, rank, us) 记录的 CSV 样本，
每次迭代取最慢 rank 作为组时延，再跨迭代计算 median、最近秩 p95、
相对 baseline 的加速比，以及相对上一轮和 baseline 的改善百分比。

约束：kernel 样本与 e2e 样本必须分开对比；会校验 rank 完整性、
无重复/非正/非有限值，以及各变体的 case 和迭代编号与 baseline 一致。
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from statistics import median


def summarize(filename, ranks):
    samples = defaultdict(dict)
    with open(filename, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        scope = "kernel" if "kernel" in (reader.fieldnames or []) else "e2e"
        for row in reader:
            key = row["case"], row["variant"], int(row["iteration"])
            if not all(key[:2]) or key[2] < 0:
                raise ValueError(f"invalid case, variant or iteration: {row}")
            rank, latency = int(row["rank"]), float(row["us"])
            if not 0 <= rank < ranks or not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"invalid sample: {row}")
            if rank in samples[key]:
                raise ValueError(f"duplicate rank: {key} {rank}")
            samples[key][rank] = latency
    if not samples:
        raise ValueError("no measured iterations")
    times = defaultdict(dict)
    for (case, variant, iteration), values in samples.items():
        if len(values) != ranks:
            raise ValueError(f"incomplete rank set: {case} {variant} {iteration}")
        times[case, variant][iteration] = max(values.values())
    return times, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args()
    times = {}
    scopes = set()
    for path in args.csv:
        batch, scope = summarize(path, args.ranks)
        scopes.add(scope)
        if len(scopes) > 1:
            raise ValueError("compare kernel samples and e2e samples separately")
        if times.keys() & batch.keys():
            raise ValueError(f"repeated case/variant in {path}")
        times.update(batch)
    variants = defaultdict(set)
    for case, variant in times:
        variants[variant].add(case)
    for variant, cases in variants.items():
        if cases != variants.get("baseline", set()):
            raise ValueError(f"case list differs from baseline for {variant}")
    out = csv.writer(sys.stdout, lineterminator="\n")
    output = []
    previous = {}
    for case, variant in sorted(times, key=lambda pair: pair[1] != "baseline"):
        rows = times[case, variant]
        baseline = times.get((case, "baseline"))
        if baseline is None or baseline.keys() != rows.keys():
            raise ValueError(f"missing or unequal baseline iteration IDs for {case}/{variant}")
        ordered = sorted(rows.values())
        p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
        typical = median(ordered)
        prior, prev_us = previous.get(case, ("baseline", median(baseline.values())))
        base_us = median(baseline.values())
        output.append(
            [
                case,
                variant,
                len(rows),
                f"{typical:.10g}",
                f"{p95:.10g}",
                f"{base_us / typical:.4f}",
                prior,
                f"{100 * (1 - typical / prev_us):.3f}",
                f"{100 * (1 - typical / base_us):.3f}",
            ]
        )
        previous[case] = variant, typical
    out.writerow(
        [
            "case",
            "variant",
            "n",
            "median_us",
            "p95_us",
            "speedup_vs_baseline",
            "previous",
            "improvement_prev_pct",
            "improvement_baseline_pct",
        ]
    )
    out.writerows(output)


if __name__ == "__main__":
    main()
