# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Runtime-owned symmetric UDMA state, resolved afresh for every launch."""

import ctypes
import itertools
import threading
import weakref
from dataclasses import dataclass
from typing import Any
from ._shmem_contract import CONTRACT, STATE_ABI

_LOCK = threading.RLock()
_GENERATIONS = itertools.count(1)
_ARENAS = {}


def current_context() -> int:
    """Query the actual current ACL context through the public C ABI."""
    library = ctypes.CDLL("libascendcl.so")
    query = library.aclrtGetCurrentContext
    query.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    query.restype = ctypes.c_int
    context = ctypes.c_void_p()
    status = int(query(ctypes.byref(context)))
    if status or not context.value:
        raise RuntimeError(f"cannot query current ACL context: status={status}")
    return int(context.value)


def current_identity():
    from catlass.base_dsl.runtime.ascend_stream_adapter import current_device
    import shmem

    return int(current_device()), current_context(), int(shmem.core.current_instance())


def arena_layout(world_size):
    if type(world_size) is not int or not 1 <= world_size <= CONTRACT["max_pes"]:
        raise ValueError("UDMA WORLD size is outside the pinned SHMEM range")
    rounds = (world_size - 1).bit_length()
    return rounds, 64 * (1 + rounds)


@dataclass(frozen=True)
class Arena:
    owner: Any
    runtime: Any
    device: int
    context: int
    instance: int
    generation: int
    address: int
    usable_bytes: int
    rounds: int
    world_size: int
    state_abi: int = STATE_ABI

    @property
    def key(self):
        return self.device, self.context, self.instance


def ensure_available(device):
    # This wrapper initializes the default SHMEM instance. Reject another own
    # runtime before a native reinitialization could invalidate its arena.
    key = int(device), current_context(), 0
    with _LOCK:
        if key in _ARENAS:
            raise RuntimeError("this ACL context/SHMEM instance already owns a synchronization arena")


def allocate(runtime, shmem):
    key = current_identity()
    if key[0] != int(runtime.device_id):
        raise RuntimeError("SHMEM runtime device differs from the current device")
    rounds, size = arena_layout(int(runtime.world_size))
    base = int(shmem.aclshmemx_get_heap_base())
    if base <= 0 or base % 64:
        raise RuntimeError("SHMEM symmetric heap must have a 64-byte aligned base")
    with _LOCK:
        if key in _ARENAS:
            raise RuntimeError("this ACL context/SHMEM instance already owns a synchronization arena")
    owner = shmem.core.calloc(1, size + 63, shmem.core.MemType.DEVICE_SIDE)
    try:
        raw = int(owner.addr)
        address = (raw + 63) & ~63
        if (
            raw < base
            or address < raw
            or address + size > raw + int(owner.length)
            or address + size > base + int(runtime.heap_size)
        ):
            raise RuntimeError("SHMEM synchronization arena lies outside its symmetric allocation")
        arena = Arena(
            owner, weakref.ref(runtime), *key, next(_GENERATIONS), address, size, rounds, int(runtime.world_size)
        )
        with _LOCK:
            if key in _ARENAS:
                raise RuntimeError("duplicate synchronization arena registration")
            _ARENAS[key] = arena
        return arena
    except Exception:
        shmem.core.free(owner)
        raise


def withdraw(arena):
    if current_identity() != arena.key:
        raise RuntimeError("finalize synchronization state in its owning ACL context/SHMEM instance")
    with _LOCK:
        if _ARENAS.get(arena.key) is not arena:
            raise RuntimeError("synchronization arena is no longer registered")
        del _ARENAS[arena.key]


def lookup():
    identity = current_identity()
    with _LOCK:
        arena = _ARENAS.get(identity)
    runtime = None if arena is None else arena.runtime()
    if (
        arena is None
        or runtime is None
        or not runtime._initialized
        or runtime._sync_arena is not arena
        or arena.owner.release_called
        or arena.state_abi != STATE_ABI
        or arena.address % 64
        or arena_layout(arena.world_size) != (arena.rounds, arena.usable_bytes)
    ):
        raise RuntimeError(
            "UDMA collective requires an active CATCCOS SHMEM synchronization arena in the current context/instance"
        )
    return arena
