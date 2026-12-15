# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""DeepEP 的本地同步、轮询退避与跨 rank 握手。"""

from catlass import tla

from catccos import tla_dist

COUNTER_WORD_OFFSET = 48 * 1024 // 4
COUNTER_WORD_STRIDE = 16


def sync_words(jobs):
    return COUNTER_WORD_OFFSET + jobs * COUNTER_WORD_STRIDE


@tla.jit
def poll_backoff() -> None:
    start = tla.arch.get_system_cycle()
    while tla.arch.get_system_cycle() - start < tla.Int64(200):
        pass


@tla.jit
def input_epoch(sync, job):
    ptr = sync.ptr_with_coord + COUNTER_WORD_OFFSET + job * COUNTER_WORD_STRIDE
    count = tla.arch.load_bypass_dcache(ptr)
    return ((count + 1) & 127) | 128


@tla.jit
def _slot_event(slot, flags, emit: tla.Constexpr):
    for index in tla.range_constexpr(len(flags)):
        if slot == index:
            emit(flags[index])


@tla.jit
def wait_event(slot, flags):
    _slot_event(slot, flags, tla.wait_flag)


@tla.jit
def set_event(slot, flags):
    _slot_event(slot, flags, tla.set_flag)


@tla.jit
def _cross_core_slot_event(slot, flags, pipe: tla.Constexpr, aiv_id: tla.Constexpr[int], emit: tla.Constexpr):
    if tla.const_expr(len(flags) == 2):
        if slot == 0:
            emit(flags[0], pipe, aiv_id=aiv_id)
        else:
            emit(flags[1], pipe, aiv_id=aiv_id)
    else:
        for index in tla.range_constexpr(len(flags)):
            if slot == index:
                emit(flags[index], pipe, aiv_id=aiv_id)


@tla.jit
def wait_cross_core_flag(slot, flags, pipe: tla.Constexpr, aiv_id: tla.Constexpr[int]):
    _cross_core_slot_event(slot, flags, pipe, aiv_id, tla.cross_core_wait_flag)


@tla.jit
def set_cross_core_flag(slot, flags, pipe: tla.Constexpr, aiv_id: tla.Constexpr[int]):
    _cross_core_slot_event(slot, flags, pipe, aiv_id, tla.cross_core_set_flag)


@tla.jit
def sync_aiv(all_aiv):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_set_flag(all_aiv, tla.pipes.MTE3)
    tla.cross_core_wait_flag(all_aiv, tla.pipes.SCALAR)


@tla.jit
def rank_handshake(sync, rank, job, jobs, world: tla.Constexpr[int], all_aiv):
    """CrossRankHandshakeInWorldSize + CrossRankSyncInWorldSize，无 SHMEM collective。"""
    slot = sync.ptr_with_coord + COUNTER_WORD_OFFSET + job * COUNTER_WORD_STRIDE
    count = tla.arch.load_bypass_dcache(slot) + 1
    # 对端可先进入下一次握手。两轮交替使用信号槽，避免覆盖尚未读到的计数。
    # 再次复用同一槽之前，双方都已完成上一轮握手。
    bank = (count & 1) * world
    for pe in tla.range(job, world, jobs):
        remote = tla_dist.shmem_ptr(sync.ptr + (bank + rank) * COUNTER_WORD_STRIDE, pe)
        tla.arch.store_bypass_dcache(remote, count)
        pe_slot = sync.ptr_with_coord + (bank + pe) * COUNTER_WORD_STRIDE
        value = tla.arch.load_bypass_dcache(pe_slot)
        # C++ GmSignalWaitBarrier 使用紧轮询；不额外插入退避。
        while value != count:
            value = tla.arch.load_bypass_dcache(pe_slot)
    tla.arch.store_bypass_dcache(slot, count)
    sync_aiv(all_aiv)
