#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Run CATCCOS correctness cases with a per-operator adapter (Python 3.9+)."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess  # nosec B404

CATEGORIES = {"smoke", "functional", "boundary", "stress", "negative", "performance"}


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a nonempty JSON array")
    seen = set()
    for case in cases:
        cid = case["case_id"]
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            raise ValueError(f"empty or duplicate case_id: {cid!r}")
        seen.add(cid)
        if case["category"] not in CATEGORIES:
            raise ValueError(f"unknown category: {cid}")
        for key in ("ranks", "repeat"):
            n = case.get(key, 1 if key == "repeat" else None)
            if type(n) is not int or n < 1:
                raise ValueError(f"{cid}: invalid {key}")
        if "defer" in case and not str(case["defer"] or "").strip():
            raise ValueError(f"{cid}: missing defer reason")
    return cases


def verify(case, result):
    if result["case_id"] != case["case_id"] or result["passed"] is not True:
        raise ValueError("case_id mismatch or checker did not pass")
    if case["category"] == "negative":
        expected = case.get("expected_error")
        if not expected or expected != result.get("observed_error"):
            raise ValueError("expected rejection not confirmed")
        return
    ranks = result["ranks"]
    if not isinstance(ranks, list) or len(ranks) != case["ranks"]:
        raise ValueError("incomplete rank results")
    seen = set()
    for row in ranks:
        rank = row["rank"]
        if type(rank) is not int or rank in seen or not 0 <= rank < case["ranks"]:
            raise ValueError(f"duplicate or invalid rank {rank}")
        seen.add(rank)
        if type(row["exit"]) is not int or row["exit"] or row["passed"] is not True:
            raise ValueError(f"rank {rank} failed")
        if type(row.get("checked", 1)) is not int or row.get("checked", 1) != case.get("repeat", 1):
            raise ValueError(f"rank {rank}: wrong number of checked launches")
        error = row.get("max_abs_error")
        if error is not None and (type(error) not in (float, int) or not math.isfinite(error) or error < 0):
            raise ValueError(f"rank {rank}: invalid max_abs_error")


def invoke(argv, directory, timeout):
    with (directory / "run.log").open("wb") as log:
        child = subprocess.Popen(  # nosec B603
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"),
        )
        try:
            rc = child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if os.name == "posix":
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                child.kill()
            child.wait()
            raise
        if rc:
            raise ValueError(f"adapter exit={rc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=180, help="seconds per case")
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path, help="new results directory")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="adapter command after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.timeout <= 0:
        parser.error("supply an adapter command and positive timeout")
    try:
        cases = load_cases(args.cases)
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    report = out / "case_matrix_report.md"
    passed = required = 0
    with report.open("w", encoding="utf-8") as table:
        print("|case_id|category|ranks|status|directory / reason|\n|---|---|---|---|---|", file=table)
        for i, case in enumerate(cases):
            directory = out / f"{i:04d}"
            status, detail = "SKIP", "Phase 6"
            if case["category"] != "performance":
                required += 1
                if case.get("defer"):
                    status, detail = "DEFER", case["defer"]
                else:
                    directory.mkdir()
                    source = directory / "case.json"
                    source.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
                    argv = [*command, str(source), str(directory)]
                    (directory / "argv.json").write_text(json.dumps(argv), encoding="utf-8")
                    try:
                        invoke(argv, directory, args.timeout)
                        verify(case, json.loads((directory / "result.json").read_text(encoding="utf-8")))
                    except subprocess.TimeoutExpired:
                        status, detail = "FAIL", f"{directory.name} timeout after {args.timeout}s"
                    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                        status, detail = "FAIL", f"{directory.name} {exc}"
                    else:
                        passed += 1
                        status, detail = "PASS", directory.name
            fields = [case["case_id"], case["category"], case["ranks"], status, detail]
            row = "|".join(str(v).replace("|", r"\|").replace("\n", " ").replace("\r", " ") for v in fields)
            print(f"|{row}|", file=table, flush=True)
        print(f"\nNon-performance cases passed: {passed}/{required}", file=table)
    print(report)
    return 0 if required and required == passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
