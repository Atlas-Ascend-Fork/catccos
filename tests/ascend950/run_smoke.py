#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the Ascend 950 precision suite in a prepared checkout or preview the CSV with --plan."""

import argparse
import csv
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SMOKE_ROOT", "/opt/catccos-smoke")).resolve()
CLOCK = time.monotonic
STATES = {
    "health": "DEVICE_UNAVAILABLE",
    "build": "BUILD_FAIL",
}


class Failure(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def dump(path, data):
    atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def by_example(cases):
    """Keep the first CSV occurrence of each example and all its variants together."""
    batches = {}
    for case in cases:
        batches.setdefault(case["example"], []).append(case)
    return batches


def plan(csv_file, select=None, cards=None):
    """One CSV row per example and variant, with a single input shape."""
    cases = []
    with csv_file.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            name = f"{row['example']}/{row['variant']}"
            if not re.fullmatch(r"(?:[\w-]+/)+[\w-]+", name):
                raise ValueError(f"Invalid identifier {name}")
            row["world_size"] = int(row["world_size"])
            if row["world_size"] < 1:
                raise ValueError(f"Expected a positive world_size for {name}")
            if not re.fullmatch(r"[\w.-]+(?:,[\w.-]+)*", row["shape"]):
                raise ValueError(f"Expected a single shape for {name}")
            if cards is not None and row["world_size"] != cards:
                continue
            case_id = f"{Path(row['example']).name}_{row['variant']}"
            if select and not (re.search(select, case_id) or re.search(select, name)):
                continue
            cases.append(dict(row, line=line, id=case_id, status="NOT_RUN", seconds=0))
    if not cases:
        raise ValueError(f"No cases matching cards={cards}, select={select}")
    batches = by_example(cases)
    for example, batch in batches.items():
        if len({case["build_args"] for case in batch}) != 1:
            raise ValueError(f"Expected the same build_args for all variants of {example}")
    return [case for batch in batches.values() for case in batch]


def stop_group(proc):
    """A script may exit before its ranks. Never reuse the pair while its group is alive."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            proc.wait()
            return
        if sig == signal.SIGTERM:
            time.sleep(0.5)
    until = CLOCK() + 5
    while CLOCK() < until:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise Failure("DEVICE_STALLED", f"Process group {proc.pid} still present after SIGKILL")


def command(stage, argv, log, cwd, deadline, env=None):
    argv = list(map(str, argv))
    with log.open("w") as out:
        print("$", shlex.join(argv), file=out, flush=True)
        if CLOCK() >= deadline:
            raise Failure("TIMEOUT", f"No time left for {stage}")
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=max(0, deadline - CLOCK()))
        except subprocess.TimeoutExpired as exc:
            stop_group(proc)
            raise Failure("TIMEOUT", f"{stage} timed out") from exc
        except BaseException:
            stop_group(proc)
            raise
    if rc:
        stop_group(proc)
        if stage != "run":
            raise Failure(STATES[stage], f"{stage} exited {rc}, see {log.name}")
    return rc


def idle(run, device):
    # A host-wide npu-smi query can hang when even one unrelated card loses its heartbeat.
    def probe(kind):
        log = run / f"{kind}-{device}.log"
        try:
            command("health", ["npu-smi", "info", "-t", kind, "-i", device], log, run, CLOCK() + 30)
        finally:
            output = log.read_text(errors="replace")
            with (run / "npu-smi.log").open("a") as history:
                print(datetime.now().astimezone().isoformat(), output, file=history)
        if not re.search(rf"^\s*NPU ID\s*:\s*{device}\s*$", output, re.MULTILINE):
            raise Failure("DEVICE_UNAVAILABLE", f"Invalid {kind} response for NPU {device}")
        return output

    if not re.search(r"^\s*Health Status\s*:\s*OK\s*$", probe("health"), re.MULTILINE):
        raise Failure("DEVICE_UNAVAILABLE", f"Unhealthy NPU {device}")
    if not re.search(r"^\s*No process in device\.\s*$", probe("proc-mem"), re.MULTILINE):
        return False
    # Some driver versions hide other users' PIDs. Also check activity and the host's idle HBM range.
    usage = probe("usages")

    def metric(name):
        match = re.search(rf"^\s*{re.escape(name)}\s*:\s*(\d+)\s*$", usage, re.MULTILINE)
        if not match:
            raise Failure("DEVICE_UNAVAILABLE", f"Missing {name} for NPU {device}")
        return int(match[1])

    capacity = metric("HBM Capacity(MB)")
    return (
        capacity > 0
        and metric("HBM Usage Rate(%)") * capacity <= 6144 * 100
        and metric("Aicore Usage Rate(%)") == metric("Aivector Usage Rate(%)") == 0
    )


def visible_devices():
    ids = (node.name.removeprefix("davinci") for node in Path("/dev").glob("davinci*"))
    return sorted(int(i) for i in ids if i.isdecimal())


def devices(run, pool, count, excluded, deadline, pairs=None):
    # Explicit pairs restrict two-card runs only. Otherwise scan the physical IDs once.
    groups = pairs if count == 2 and pairs else [pool]
    visible = set(pool)
    failures = {}
    while True:
        busy, ready = set(), set()
        for group in groups:
            candidates = [i for i in group if i in visible and i not in excluded and i not in busy]
            if len(candidates) < count:
                continue
            selected = []
            for device in candidates:
                if device not in ready:
                    try:
                        available = idle(run, device)
                    except (Failure, OSError) as exc:
                        failures[device] = failures.get(device, 0) + 1
                        if failures[device] >= 3 or CLOCK() >= deadline:
                            excluded[device] = str(exc)
                        else:
                            busy.add(device)
                        continue
                    failures.pop(device, None)
                    if not available:
                        busy.add(device)
                        continue
                    ready.add(device)
                selected.append(device)
                if len(selected) == count:
                    return selected
        if not busy or CLOCK() >= deadline:
            raise Failure("DEVICE_UNAVAILABLE", f"Need {count} cards, visible={pool}, busy={busy}, excluded={excluded}")
        time.sleep(min(15, max(0, deadline - CLOCK())))


def container_device_ids():
    """npu-smi probes physical cards. aclrtSetDevice needs the container's user IDs."""
    import ctypes

    acl = ctypes.CDLL("libascendcl.so")

    def check(api, *args):
        rc = api(*args)
        if rc:
            raise Failure("DEVICE_UNAVAILABLE", f"{api.__name__} failed with {rc}")

    check(acl.aclInit, None)
    try:
        count = ctypes.c_uint32()
        check(acl.aclrtGetDeviceCount, ctypes.byref(count))
        mapping = {}
        for user_id in range(count.value):
            physical = ctypes.c_int32()
            check(acl.aclrtGetPhyDevIdByUserDevId, user_id, ctypes.byref(physical))
            mapping[physical.value] = user_id
        if not mapping or len(mapping) != count.value:
            raise Failure("DEVICE_UNAVAILABLE", f"Invalid container device mapping {mapping}")
        return mapping
    finally:
        acl.aclFinalize()


def prepare_example(src, work, case):
    """Give run.sh its usual repository layout, with private scripts, shapes and outputs."""
    root = work / "sandbox"
    relative = Path("examples") / case["example"]
    example = root / relative
    original = src / relative
    scripts = original / "scripts"
    if not (scripts / "run.sh").is_file() or not (scripts / "test_shapes.csv").is_file():
        raise Failure("CONFIG_FAIL", f"Missing run.sh or test_shapes.csv in {relative}/scripts")
    with (scripts / "test_shapes.csv").open(encoding="utf-8-sig") as stream:
        header = stream.readline().strip()
    shape = case["shape"]
    if not header or header.count(",") != shape.count(","):
        raise Failure("CONFIG_FAIL", f"Expected one row matching {header}, got {shape!r}")

    shutil.copytree(
        original, example, ignore=shutil.ignore_patterns("build", "build_*", "out", "output", "logs", "test_shapes.csv")
    )
    for shared in ("3rdparty", "examples/utils"):
        (root / shared).symlink_to(src / shared, target_is_directory=True)
    # Native scripts may build at repository level or inside the example.
    for source, destination in ((src, root), (original, example)):
        for directory in source.glob("build*"):
            if directory.is_dir():
                (destination / directory.name).symlink_to(directory, target_is_directory=True)
    shapes = example / "scripts/test_shapes.csv"
    shapes.write_text(f"{header}\n{shape}\n", encoding="utf-8")

    env = dict(pair.split("=", 1) for pair in shlex.split(case["run_env"]))
    # setup.sh asks Git for the project root. Keep its cd and output paths inside this case.
    env.update(
        GIT_DIR=str(src / ".git"),
        GIT_WORK_TREE=str(root),
        GIT_OPTIONAL_LOCKS="0",
        CSV_FILE=str(shapes),
        LOG_DIR=str(work / "logs"),
        ASCEND_PROCESS_LOG_PATH=str(work / "cann"),
    )
    # Some scripts accept a bootstrap address, others bind a fixed port and run serially.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["IPPORT"] = env["IP_PORT"] = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    device_list = ",".join(map(str, case.get("runtime_devices", case["devices"])))
    return example, ["bash", "scripts/run.sh", device_list, *shlex.split(case["args_after_devices"])], env


def clean_log(text):
    # Strip terminal colours, cursor commands and other non-printable controls.
    text = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text.replace("\r\n", "\n").replace("\r", "\n"))


def check_run(work, case):
    """Respect run.sh's status and reject missing or contradictory success logs."""
    log = clean_log((work / "run.log").read_text(errors="replace"))
    if re.search(r"aclError:\s*[1-9]", log):
        raise Failure("RUNTIME_FAIL", "ACL runtime error, see run.log")
    if re.search(r"(?m)^(?:ERROR\s*$|\[FAILED\]|\S.*:\s+FAIL\b)", log):
        raise Failure("ACCURACY_FAIL", "Verification failed, see run.log")
    if case["returncode"]:
        raise Failure("RUNTIME_FAIL", f"run.sh exited {case['returncode']}, see run.log")
    if re.search(r"(?m)^\s*(?:\[ERROR\]|Traceback \(most recent call last\):|\[SKIP\b)", log):
        raise Failure("RUNTIME_FAIL", "Script reported an error or skipped the case, see run.log")
    if not re.search(r"\bPASS(?:ED)?\b", log):
        raise Failure("ACCURACY_FAIL", "No explicit verification success in run.log")


def run_case(run, src, case, timeout):
    work = run / "cases" / str(case["line"])
    (work / "cann").mkdir(parents=True)
    start = CLOCK()
    try:
        example, argv, env = prepare_example(src, work, case)
        case["returncode"] = command("run", argv, work / "run.log", example, start + timeout, env)
        check_run(work, case)
        case["status"] = "PASS"
        for directory in (work / "sandbox", work / "cann", *(work / "logs").glob("*/data")):
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory)
    except Failure as exc:
        case.update(status=exc.status, reason=str(exc))
    except Exception as exc:  # noqa: BLE001 - preserve failure diagnostics for the next case
        case.update(status="INFRA_FAIL", reason=str(exc))
        (work / "exception.log").write_text(traceback.format_exc())
    finally:
        case["seconds"] = round(CLOCK() - start, 2)
        dump(work / "result.json", case)
        print(case["status"], case["id"], case["seconds"], case.get("reason", ""), flush=True)


def read_log(path, root):
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        return ""
    return re.sub(r"https?://\S+", "[url]", clean_log(path.read_text(errors="replace")))


def case_log(run, case):
    work = run / "cases" / str(case["line"])
    # Only use device messages from this case, never other jobs sharing the host.
    errors = []
    for path in sorted((work / "cann").glob("debug/device-*/*.log")):
        if not path.is_file() or not path.resolve().is_relative_to(work.resolve()):
            continue
        # A device error can be buried in megabytes of tracing. Filter before truncating.
        with path.open("rb") as stream:
            for line in stream:
                if b"undefined symbol" in line:
                    errors.insert(0, line[:2048])
                    break
                if len(errors) < 12 and (b"[ERROR]" in line or b"[EXCEPTION]" in line):
                    errors.append(line[:2048])
    main = read_log(work / "run.log", work) + read_log(work / "exception.log", work)
    device = clean_log(b"".join(errors[:12]).decode(errors="replace"))
    return re.sub(r"https?://\S+", "[url]", f"{device}\n{main}").strip()


def report(run, state):
    cases = state["cases"]
    counts = Counter(c["status"] for c in cases)
    state["counts"] = dict(counts)
    ok = bool(cases) and counts["PASS"] == len(cases) and not state.get("error")
    state["status"] = ("PASS" if ok else "FAIL") if state.get("finished") else "RUNNING"
    dump(run / "result.json", state)
    if not state.get("finished"):
        return ok

    failed = len(cases) - counts["PASS"] - counts["NOT_RUN"]
    summary = [
        f"## CATCCOS · {state['status']}",
        "",
        f"通过 {counts['PASS']}/{len(cases)} · 失败 {failed} · 未执行 {counts['NOT_RUN']} · 耗时 {state['seconds']:.1f} s",
        "",
        f"CATCCOS {state.get('commit', 'unknown')} · CANN {state.get('cann') or 'unknown'}",
    ]
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    if state.get("error"):
        error = clean_log(state["error"])
        summary.extend(("", "    " + error.replace("\n", "\n    ")))
        atomic(logs / "environment.log", error + "\n")

    table = [
        "| 用例 | Shape | 物理卡 | 结果 | 编译 (s) | 运行 (s) |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    with (run / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["用例", "算子", "变体", "Shape", "物理卡", "结果", "编译秒数", "运行秒数", "说明", "提交", "CANN"]
        )
        for case in cases:
            build = state["builds"].get(case["example"], {})
            reason = clean_log(case.get("reason", "")).split(", see ")[0]
            cards = " / ".join(map(str, case.get("devices", [])))
            status = case["status"]
            name = case["id"]
            fields = [case["shape"], cards, status, build.get("seconds", ""), case["seconds"]]
            writer.writerow(
                [name, case["example"], case["variant"], *fields, reason, state.get("commit"), state.get("cann")]
            )
            table.append("| " + " | ".join(map(str, [name, *fields])) + " |")
            if status == "NOT_RUN":
                continue

            title = f"{status}  {case['id']}  {reason}".rstrip()
            compile_log = read_log(run / build["log"], run) if build.get("log") else ""
            run_log = case_log(run, case)
            atomic(
                logs / f"{name}.log",
                f"{title}\nShape {case['shape']} · NPU {cards}\n\n"
                f"[build] {build.get('seconds', 0)} s\n{compile_log}\n"
                f"[run] {case['seconds']} s\n{run_log}\n",
            )
            if status == "PASS":
                continue
            lines = (run_log or compile_log).splitlines()
            pattern = r"error|fail|exception|fault|timeout|undefined symbol"
            errors = [s for s in lines if re.search(pattern, s, re.IGNORECASE)]
            summary.extend(("", f"### {status} · {case['id']}", ""))
            if reason:
                summary.append("    " + reason.replace("\n", "\n    "))
            summary.extend("    " + s[:400] for s in list(dict.fromkeys(errors or lines[-3:]))[:3])
    if cases:
        summary.extend(("", *table))
    atomic(run / "summary.txt", clean_log("\n".join(summary)) + "\n")
    return ok


def build(run, src, case, deadline):
    """Run the example's own build script once, without interpreting its build system."""
    name = case["example"]
    directory = src / "examples" / name
    if not (directory / "scripts/build.sh").is_file():
        raise Failure("BUILD_FAIL", f"Missing {name}/scripts/build.sh")
    args = shlex.split(case.get("build_args", ""))
    env = {}
    while args and re.match(r"^[A-Za-z_]\w*=", args[0]):
        key, value = args.pop(0).split("=", 1)
        env[key] = value
    log = run / "build-logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command("build", ["bash", "-e", "scripts/build.sh", *args], log, directory, deadline, env)


def run_suite(run, state, opts, start):
    excluded = {}
    mapping = state.get("device_map")
    pool = sorted(mapping) if mapping is not None else visible_devices()
    deadline = start + 4800
    for name, cases in by_example(state["cases"]).items():
        # A later build.sh may clean the shared build directory.
        if CLOCK() >= deadline:
            for case in cases:
                case.update(status="JOB_TIMEOUT", reason="Job budget reached before build")
            continue
        started = CLOCK()
        info = state["builds"][name] = {"status": "BUILDING", "log": f"build-logs/{name}.log"}
        print("BUILD", name, flush=True)
        try:
            build(run, opts.source, cases[0], min(deadline, started + opts.build_timeout))
            info["status"] = "PASS"
        except (Failure, OSError, ValueError) as exc:
            status = "BUILD_TIMEOUT" if getattr(exc, "status", None) == "TIMEOUT" else "BUILD_FAIL"
            info.update(status=status, reason=str(exc))
            for case in cases:
                case.update(status=status, reason=f"{exc} ({info['log']})")
            print(status, name, str(exc), flush=True)
            continue
        finally:
            info["seconds"] = round(CLOCK() - started, 2)
            state["setup_seconds"] = round(state["setup_seconds"] + info["seconds"], 2)
            report(run, state)

        for case in cases:
            try:
                if CLOCK() >= deadline:
                    raise Failure("JOB_TIMEOUT", "Job budget reached before dispatch")
                wait_until = min(deadline, CLOCK() + opts.device_wait)
                case["devices"] = devices(run, pool, case["world_size"], excluded, wait_until, opts.device_pairs)
                if mapping is not None:
                    case["runtime_devices"] = [mapping[i] for i in case["devices"]]
                print("Physical NPUs", case["devices"], case["id"], flush=True)
                remaining = deadline - CLOCK()
                if remaining <= 0:
                    raise Failure("JOB_TIMEOUT", "Job budget reached while waiting for devices")
                run_case(run, opts.source, case, min(opts.case_timeout, remaining))
                if case["status"] == "DEVICE_STALLED":
                    excluded.update({i: f"Stalled in {case['id']}" for i in case["devices"]})
            except Failure as exc:
                case.update(status=exc.status, reason=str(exc))
            report(run, state)


def case_file():
    if os.getenv("SMOKE_CASES"):
        return Path(os.environ["SMOKE_CASES"]).resolve()
    local = HERE / "smoke_cases.csv"
    return local if local.is_file() else ROOT / "cases/smoke_cases.csv"


def record_source(run, src, state):
    """Verify the checkout supplied by CI before running any build scripts."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=src, text=True, timeout=30, stderr=subprocess.STDOUT)

    try:
        commit = git("rev-parse", "HEAD").strip()
        modules = git("submodule", "status", "--", "3rdparty/catlass", "3rdparty/shmem").splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        raise Failure("SOURCE_FAIL", f"Cannot inspect {src}: {exc}") from exc
    state.update(commit=commit, submodules=[line.strip() for line in modules])
    atomic(run / "commit.txt", commit + "\n")
    atomic(run / "submodules.txt", "\n".join(state["submodules"]) + "\n")
    if state["requested_sha"] and state["requested_sha"] != commit:
        raise Failure("SOURCE_FAIL", f"Unexpected checkout {commit}")
    if len(modules) != 2 or any(not line.startswith(" ") for line in modules):
        raise Failure("SOURCE_FAIL", "Check CATLASS and SHMEM revisions in submodules.txt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=HERE.parents[1], help="Prepared CATCCOS checkout for builds")
    parser.add_argument("--cards", type=int, help="Only run cases using this many cards")
    parser.add_argument("--select", help="Filter case ID or example/variant by regex")
    parser.add_argument("--case-timeout", type=int, default=180)
    parser.add_argument("--device-wait", type=int, default=300)
    parser.add_argument("--container", action="store_true", help="Map physical NPU IDs to CANN user IDs inside Docker")
    parser.add_argument(
        "--device-pairs", "--mte-pairs", help='Restrict physical pairs in priority order, e.g. "2,5 3,7"'
    )
    parser.add_argument("--build-timeout", type=int, default=1200, help="Maximum seconds for each build.sh")
    parser.add_argument("--plan", action="store_true", help="List selected cases without using an NPU")
    opts = parser.parse_args()
    if min(opts.case_timeout, opts.build_timeout) <= 0 or opts.device_wait < 0:
        parser.error("Require positive timeouts and --device-wait >= 0")
    if opts.device_pairs is not None:
        if not re.fullmatch(r"[0-9]+,[0-9]+(?: +[0-9]+,[0-9]+)*", opts.device_pairs):
            parser.error('Expected --device-pairs "2,5 3,7"')
        opts.device_pairs = [list(map(int, pair.split(","))) for pair in opts.device_pairs.split()]
        if any(a == b for a, b in opts.device_pairs):
            parser.error("Specify two distinct devices per pair")
    sheet = case_file()
    if opts.plan:
        try:
            cases = plan(sheet, opts.select, opts.cards)
        except (KeyError, ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"{len(by_example(cases))} examples | {len(cases)} cases")
        for case in cases:
            print(f"{case['id']}  cards={case['world_size']}  shape={case['shape']}")
        return 0

    import fcntl  # Offline planning also works outside Linux.

    if os.geteuid() == 0:
        parser.error("Run the smoke test as a regular user")
    opts.source = opts.source.resolve()
    os.umask(0o027)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        print("Another CATCCOS run owns the lock", file=sys.stderr)
        return 75
    start = CLOCK()
    run = ROOT / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + secrets.token_hex(4))
    run.mkdir()
    print(run, flush=True)
    state = {
        "run": run.name,
        "started": datetime.now(timezone.utc).astimezone().isoformat(),
        "cards": opts.cards,
        "filter": opts.select,
        "cases": [],
        "cann": os.getenv("SMOKE_CANN_VERSION") or os.getenv("ASCEND_HOME_PATH"),
        "python": sys.version,
        "builds": {},
        "build_timeout": opts.build_timeout,
        "case_timeout": opts.case_timeout,
        "device_pairs": opts.device_pairs,
        "requested_sha": os.getenv("EXPECTED_SHA"),
    }
    try:
        shutil.copy(sheet, run / "smoke_cases.csv")
        shutil.copy(__file__, run / "run_smoke.py")
        state["cases"] = plan(run / "smoke_cases.csv", opts.select, opts.cards)
        record_source(run, opts.source, state)
        if opts.container:
            # Another job may take devices while CANN and Python are being installed.
            # On 950DT the driver claims devices during aclInit, before the first case.
            count = min(case["world_size"] for case in state["cases"])
            devices(run, visible_devices(), count, {}, CLOCK() + opts.device_wait, opts.device_pairs)
            state["device_map"] = container_device_ids()
            print("NPU physical -> runtime", state["device_map"], flush=True)
        dump(run / "manifest.json", state)
        report(run, state)
        state["setup_seconds"] = round(CLOCK() - start, 2)
        run_suite(run, state, opts, start)
    except Exception as exc:  # noqa: BLE001 - archive infrastructure failures
        (run / "exception.log").write_text(traceback.format_exc())
        state["error"] = f"{getattr(exc, 'status', 'INFRA_FAIL')}: {exc}"
    finally:
        state.update(finished=datetime.now(timezone.utc).astimezone().isoformat(), seconds=round(CLOCK() - start, 2))
        ok = report(run, state)
        link = "latest-manual" if opts.cards or opts.select else "latest"
        temp = ROOT / f".{run.name}.link"
        temp.symlink_to(run.relative_to(ROOT))
        temp.replace(ROOT / link)
        lock.close()
        print(run, state["status"], state["counts"], state.get("error", ""), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
