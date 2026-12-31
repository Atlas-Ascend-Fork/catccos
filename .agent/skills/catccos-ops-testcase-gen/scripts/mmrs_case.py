#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Generate and verify row-sharded FP16-input Matmul + ReduceScatter cases."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def generate(args):
    m, k, n = args.shape
    if min(m, k, n, args.ranks) < 1 or m % args.ranks:
        raise ValueError("M, K, N and ranks must be positive; M must divide evenly across ranks")
    # A fresh directory prevents a stale device output from passing a retry.
    args.directory.mkdir(parents=True, exist_ok=False)
    total = np.zeros((m, n), dtype=np.float32)
    for rank in range(args.ranks):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, rank]))
        a = rng.integers(-2, 3, size=(m, k), dtype=np.int16).astype(np.float16)
        b = rng.integers(-2, 3, size=(k, n), dtype=np.int16).astype(np.float16)
        a.tofile(args.directory / f"rank_{rank}_a.bin")
        b.tofile(args.directory / f"rank_{rank}_b.bin")
        total += a.astype(np.float32) @ b.astype(np.float32)
    np.save(args.directory / "expected.npy", total.reshape(args.ranks, m // args.ranks, n))


def compare(args):
    expected = np.load(args.directory / "expected.npy", allow_pickle=False)
    dtype = np.dtype(args.dtype)
    if args.layout == "combined":
        combined = np.fromfile(args.directory / "output.bin", dtype=dtype)
        outputs = combined.reshape(expected.shape)
    else:
        outputs = [np.fromfile(args.directory / f"rank_{r}_output.bin", dtype=dtype) for r in range(len(expected))]
    results = []
    for r, values in enumerate(outputs):
        golden = expected[r].astype(dtype).astype(np.float32)
        actual = values.reshape(golden.shape).astype(np.float32)
        ok = np.isclose(actual, golden, atol=args.atol, rtol=args.rtol) & np.isfinite(actual)
        bad = np.argwhere(~ok)
        first = tuple(bad[0]) if bad.size else None
        print(f"rank={r} mismatches={len(bad)} max_abs={np.abs(actual - golden).max():g} first={first}")
        results.append(
            {
                "rank": r,
                "passed": len(bad) == 0,
                "mismatches": len(bad),
                "first": [int(i) for i in first] if first is not None else None,
                "max_abs_error": float(np.abs(actual - golden).max()) if np.isfinite(actual).all() else None,
            }
        )
    return results


def check(args):
    return int(not all(row["passed"] for row in compare(args)))


def run_950(args):
    """Adapter for the single-launch, row-major FP16 Ascend 950 C++ example."""
    case = json.loads(args.case.read_text(encoding="utf-8"))
    devices = [int(i) for i in args.devices.split(",")]
    ranks = case["ranks"]
    if len(devices) != ranks or len(set(devices)) != ranks or min(devices) < 0:
        raise ValueError("supply one distinct device per rank")
    if not 0 < args.port < 65536:
        raise ValueError("invalid bootstrap port")
    if case["category"] not in {"smoke", "functional", "boundary"} or case.get("repeat", 1) != 1:
        raise ValueError("this example checks one positive launch per process")
    if case["dtype"] != "f16" or any(case.get(k, "row") != "row" for k in ("layout_a", "layout_b")):
        raise ValueError("expected row-major FP16 inputs")
    supported = {
        "case_id",
        "category",
        "scale",
        "ranks",
        "m",
        "n",
        "k",
        "dtype",
        "layout_a",
        "layout_b",
        "seed",
        "repeat",
        "atol",
        "rtol",
    }
    if set(case) - supported:
        raise ValueError(f"unhandled case fields: {sorted(set(case) - supported)}")
    m, k, n = (case[key] for key in ("m", "k", "n"))
    if any(type(x) is not int or not 0 < x < 2**31 for x in (m, k, n)):
        raise ValueError("expected positive M, K, N within the example CLI range")
    data = args.out / "data"
    params = argparse.Namespace(
        directory=data,
        ranks=ranks,
        shape=(m, k, n),
        seed=case["seed"],
        layout="combined",
        dtype="float16",
        atol=case.get("atol", 0),
        rtol=case.get("rtol", 0),
    )
    if not all(np.isfinite(x) and x >= 0 for x in (params.atol, params.rtol)):
        raise ValueError("invalid tolerances")
    generate(params)
    workers = []
    try:
        for rank in range(ranks):
            command = [
                str(args.exe.resolve()),
                str(ranks),
                str(rank),
                f"tcp://127.0.0.1:{args.port}",
                str(m),
                str(n),
                str(k),
                str(data),
                ",".join(map(str, devices)),
            ]
            with (args.out / f"rank-{rank}.log").open("wb") as log:
                workers.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        codes = [worker.wait() for worker in workers]
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    rows = [{"rank": i, "passed": False} for i in range(ranks)] if any(codes) else compare(params)
    for row, code in zip(rows, codes):
        row.update({"exit": code, "checked": 0 if any(codes) else 1})
    passed = all(row["passed"] for row in rows)
    result = {"case_id": case["case_id"], "passed": passed, "ranks": rows}
    (args.out / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    gen = modes.add_parser("generate")
    gen.add_argument("directory", type=Path)
    gen.add_argument("--shape", type=int, nargs=3, metavar=("M", "K", "N"), required=True)
    gen.add_argument("--ranks", type=int, required=True)
    gen.add_argument("--seed", type=int, default=19)
    verify = modes.add_parser("check")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--layout", choices=("combined", "per-rank"), required=True)
    verify.add_argument("--dtype", choices=("float16", "float32"), required=True)
    verify.add_argument("--atol", type=float, default=0)
    verify.add_argument("--rtol", type=float, default=0)
    adapter = modes.add_parser("run-950", help="use with run_case_matrix.py on the FP16 C++ example")
    adapter.add_argument("--exe", type=Path, required=True)
    adapter.add_argument("--devices", required=True)
    adapter.add_argument("--port", type=int, required=True)
    adapter.add_argument("case", type=Path)
    adapter.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "run-950":
        return run_950(args)
    if args.mode == "generate":
        generate(args)
        return 0
    return check(args)


if __name__ == "__main__":
    raise SystemExit(main())
