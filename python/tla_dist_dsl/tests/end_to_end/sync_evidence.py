# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Trace original cache/ACL calls in the test process, restoring every wrapper."""

from contextlib import contextmanager
import sys


def write_record(line):
    """Emit one short record without print's separate text/newline writes."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


@contextmanager
def compilation_trace(execution):
    state = {"memory_hits": [], "manifests": [], "hivmc_commands": [], "completed": False}
    memory = execution._get_memory_cached_function
    manifest = execution._load_manifest
    command = execution._build_hivmc_a5_command

    def lookup(key):
        result = memory(key)
        state["memory_hits"].append(result is not None)
        return result

    def read_manifest(path):
        result = manifest(path)
        state["manifests"].append(str(path))
        return result

    def build_command(**kwargs):
        result = command(**kwargs)
        state["hivmc_commands"].append([str(value) for value in result])
        return result

    execution._get_memory_cached_function = lookup
    execution._load_manifest = read_manifest
    execution._build_hivmc_a5_command = build_command
    try:
        yield state
    except BaseException:
        raise
    else:
        state["completed"] = True
    finally:
        execution._get_memory_cached_function = memory
        execution._load_manifest = manifest
        execution._build_hivmc_a5_command = command
        state["phase"] = (
            "memory"
            if any(state["memory_hits"])
            else "fresh"
            if state["hivmc_commands"]
            else "disk"
            if state["manifests"]
            else "unproven"
        )


@contextmanager
def native_load_trace(acl, record):
    load = acl.rt.binary_load_from_data
    function = acl.rt.binary_get_function

    def binary_load(data, size, options):
        result = load(data, size, options)
        record(
            "native-load",
            {
                "binary_size": int(size),
                "options": options,
                "result": [None if value is None else int(value) for value in result],
            },
        )
        return result

    def get_function(handle, name):
        result = function(handle, name)
        record(
            "native-function",
            {
                "binary_handle": int(handle),
                "logical_name": str(name),
                "result": [None if value is None else int(value) for value in result],
            },
        )
        return result

    acl.rt.binary_load_from_data = binary_load
    acl.rt.binary_get_function = get_function
    try:
        yield
    finally:
        acl.rt.binary_load_from_data = load
        acl.rt.binary_get_function = function
