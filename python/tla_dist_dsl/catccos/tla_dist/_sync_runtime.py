# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exact single-side load dispatch and resident batch launch, leaving other kernels alone."""

from __future__ import annotations
import ctypes
import threading
import struct
from dataclasses import dataclass
from catlass.base_dsl.jit_executor import ExecutionArgs
from typing import Any
from ._sync_metadata import AIV_MTE, PAIRED_MTE, SYNC_MODES
from ._sync_state import current_context, lookup
from ._shmem_contract import STATE_ABI, exact

_LOCK = threading.RLock()
_INSTALLED = False
_HANDLES: dict[tuple[int, int], tuple[int, bool, int]] = {}


def resident_block_limit(device: int, *, ratio: int = 0) -> int:
    from catlass.execution import TlaRuntimeUnavailableError

    try:
        library = ctypes.CDLL("libascendcl.so")
        query = library.aclrtGetDeviceInfo
        query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        query.restype = ctypes.c_int

        def count(attribute):
            value = ctypes.c_int64()
            status = int(query(device, attribute, ctypes.byref(value)))
            if status or value.value <= 0:
                raise TlaRuntimeUnavailableError(
                    f"cannot verify collective residency: attribute={attribute}, status={status}"
                )
            return int(value.value)

        vectors = count(201)
        return min(count(102), vectors // ratio) if ratio else vectors
    except (OSError, AttributeError) as error:
        raise TlaRuntimeUnavailableError("cannot query collective core residency") from error


def launch_sync_kernel(**kwargs: Any) -> None:
    import acl
    from catlass.execution import TlaUnsupportedAbiError
    from catlass.base_dsl.runtime.ascend import _launch_config, check_acl_errors

    blocks = kwargs["block_num"]
    if not exact(blocks, int) or blocks <= 0:
        raise TlaUnsupportedAbiError("collective block_num must be a positive integer")
    device = kwargs.get("device_id")
    if not exact(device, int):
        raise TlaUnsupportedAbiError("collective launch is missing the actual device identity")
    limit = resident_block_limit(device, ratio=kwargs.get("sync_ratio", 0))
    if blocks > limit:
        raise TlaUnsupportedAbiError(f"collective block_num={blocks} exceeds resident vector limit {limit}")
    print_config = kwargs.get("print_config")
    if print_config is not None and print_config.print_argument_layout:
        raise TlaUnsupportedAbiError("collective does not support device print contexts")
    config = _launch_config(kwargs.get("dyn_ubuf_bytes", 0))
    if kwargs.get("sync_batch", True):
        config.append({"id": 1, "value": 1})  # CANN 9.2 SCHEM_MODE, batch.
    payload = kwargs["payload"] or bytes(ctypes.sizeof(ctypes.c_uint64))
    host = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    check_acl_errors(
        acl.rt.launch_kernel_with_host_args(
            int(kwargs["function_handle"]),
            blocks,
            int(kwargs["stream"]),
            config,
            ctypes.addressof(host),
            len(payload),
            [],
            0,
        ),
        "acl.rt.launch_kernel_with_host_args(collective)",
    )


def install() -> None:
    global _INSTALLED
    from catlass import execution
    from catlass.base_dsl.runtime.ascend_stream_adapter import current_device

    with _LOCK:
        if _INSTALLED:
            return
        original_load = execution.load_binary
        original_launch = execution.launch_kernel

        def load_binary(**kwargs):
            mode = kwargs.get("kernel_mode")
            selected = mode in SYNC_MODES
            batch = mode != AIV_MTE
            ratio = PAIRED_MTE.get(kwargs.get("kernel_mode"), 0)
            if selected:
                kwargs = {
                    **kwargs,
                    "kernel_mode": "mix" if batch else "aiv",
                }  # Explicit [] magic options; logical name unchanged.
            context = current_context() if selected else None
            result = original_load(**kwargs)
            key = (int(current_device()), int(result[1]))
            with _LOCK:
                _HANDLES.pop(key, None)
                if selected:
                    _HANDLES[key] = (ratio, batch, context)
            return result

        def launch_kernel(**kwargs):
            key = (int(kwargs.get("device_id", -1)), int(kwargs["function_handle"]))
            with _LOCK:
                selected = key in _HANDLES
                ratio, batch, context = _HANDLES.get(key, (0, False, None))
            if selected and current_context() != context:
                from catlass.execution import TlaUnsupportedAbiError

                raise TlaUnsupportedAbiError(
                    "collective function was loaded in another ACL context; create a new compiled function in the current context"
                )
            return (
                launch_sync_kernel(**kwargs, sync_ratio=ratio, sync_batch=batch)
                if selected
                else original_launch(**kwargs)
            )

        execution.load_binary = load_binary
        execution.launch_kernel = launch_kernel
        _INSTALLED = True


@dataclass(frozen=True)
class SyncExecutionArgs(ExecutionArgs):
    sync_state_abi: int = STATE_ABI
    sync_state_tail_bytes: int = 8

    def generate_launch_payload(self, launch_args):
        if self.sync_state_abi != STATE_ABI or self.sync_state_tail_bytes != 8:
            raise ValueError("unsupported internal UDMA state payload ABI")
        payload = super().generate_launch_payload(launch_args)
        if len(payload) % 8:
            raise ValueError("the user Host ABI payload is not aligned for its internal state tail")
        return payload + struct.pack("<Q", lookup().address)
