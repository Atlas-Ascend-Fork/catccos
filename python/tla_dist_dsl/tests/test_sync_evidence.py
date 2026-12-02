# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check trace instrumentation and exception restoration without claiming SDK work."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec = importlib.util.spec_from_file_location(
    "sync_evidence_test", Path(__file__).parent / "end_to_end/sync_evidence.py"
)
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


@pytest.mark.parametrize("phase", ["fresh", "memory", "disk"])
def test_trace_records_actual_called_path(phase):
    execution = SimpleNamespace(
        _get_memory_cached_function=lambda key: object() if phase == "memory" else None,
        _load_manifest=lambda path: {},
        _build_hivmc_a5_command=lambda **kwargs: ["hivmc-a5", "actual.mlir"],
    )
    original = dict(vars(execution))
    with evidence.compilation_trace(execution) as state:
        execution._get_memory_cached_function("key")
        if phase == "fresh":
            execution._build_hivmc_a5_command()
        if phase == "disk":
            execution._load_manifest("manifest.json")
    assert state["phase"] == phase and state["completed"]
    assert vars(execution) == original


@pytest.mark.parametrize("failure", [RuntimeError("compile"), KeyboardInterrupt(), GeneratorExit()])
def test_compile_trace_propagates_failure_and_restores_hooks(failure):
    execution = SimpleNamespace(
        _get_memory_cached_function=lambda key: None,
        _load_manifest=lambda path: {},
        _build_hivmc_a5_command=lambda **kwargs: ["hivmc-a5", "actual.mlir"],
    )
    original = dict(vars(execution))
    with pytest.raises(failure.__class__) as caught, evidence.compilation_trace(execution) as state:
        raise failure
    assert caught.value is failure
    assert not state["completed"] and state["phase"] == "unproven"
    assert vars(execution) == original


def test_native_trace_and_exception_restore():
    events = []
    acl = SimpleNamespace(
        rt=SimpleNamespace(
            binary_load_from_data=lambda data, size, options: (7, 0), binary_get_function=lambda handle, name: (8, 0)
        )
    )
    original = dict(vars(acl.rt))
    with (
        pytest.raises(RuntimeError),
        evidence.native_load_trace(acl, lambda kind, record: events.append((kind, record))),
    ):
        acl.rt.binary_load_from_data(0, 128, [])
        acl.rt.binary_get_function(7, "logical")
        raise RuntimeError("launch failure")
    assert vars(acl.rt) == original
    assert events[0][1]["options"] == [] and events[1][1]["logical_name"] == "logical"


def test_short_record_is_one_write_and_flush(monkeypatch):
    events = []
    stream = SimpleNamespace(
        write=lambda value: events.append(("write", value)), flush=lambda: events.append(("flush",))
    )
    monkeypatch.setattr(evidence.sys, "stdout", stream)
    evidence.write_record("DEVICE_PASS probe rank=1 launches=6")
    assert events == [("write", "DEVICE_PASS probe rank=1 launches=6\n"), ("flush",)]
