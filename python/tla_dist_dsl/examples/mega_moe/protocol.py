# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""DeepEP 的本地同步、轮询退避、跨 rank 握手与工作区重置。"""

from catlass import tla

from catccos import tla_dist

COUNTER_WORD_OFFSET = 48 * 1024 // 4
COUNTER_WORD_STRIDE = 16


@tla.jit
def poll_backoff() -> None:
    start = tla.arch.get_system_cycle()
    while tla.arch.get_system_cycle() - start < tla.Int64(200):
        pass


def sync_words(jobs):
    return COUNTER_WORD_OFFSET + jobs * COUNTER_WORD_STRIDE


def initial_sync_tensor(jobs, epoch=0x81):
    import torch

    result = torch.zeros((sync_words(jobs), 1), dtype=torch.int32)
    # 保证第一次握手的计数为正，不会与零初始化的 peer 槽混淆。
    result[COUNTER_WORD_OFFSET::COUNTER_WORD_STRIDE, 0] = ((epoch & 127) - 1) & 127
    return result


@tla.jit
def input_epoch(sync, job):
    count = tla.arch.load_bypass_dcache(sync.ptr_with_coord + COUNTER_WORD_OFFSET + job * COUNTER_WORD_STRIDE)
    return ((count + 1) & 127) | 128


@tla.jit
def advance_input_epoch(sync, job):
    slot_ptr = sync.ptr_with_coord + COUNTER_WORD_OFFSET + job * COUNTER_WORD_STRIDE
    tla.arch.store_bypass_dcache(slot_ptr, tla.arch.load_bypass_dcache(slot_ptr) + 1)


@tla.jit
def sync_mixed_aiv(arrived, release):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_set_flag(arrived, tla.pipes.MTE3)
    tla.cross_core_wait_flag(release, tla.pipes.SCALAR)


@tla.jit
def sync_mixed_aic(arrived, all_aic, release):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_wait_flag(arrived, tla.pipes.SCALAR)
    tla.cross_core_set_flag(all_aic, tla.pipes.FIX)
    tla.cross_core_wait_flag(all_aic, tla.pipes.SCALAR)
    tla.cross_core_set_flag(release, tla.pipes.SCALAR)


@tla.jit
def sync_aiv(all_aiv):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_set_flag(all_aiv, tla.pipes.MTE3)
    tla.cross_core_wait_flag(all_aiv, tla.pipes.SCALAR)


@tla.jit
def rank_handshake(sync, rank, job, jobs, world: tla.Constexpr[int], all_aiv):
    """CrossRankHandshakeInWorldSize + CrossRankSyncInWorldSize，无 SHMEM collective。"""
    local_ptr = sync.ptr_with_coord
    slot_ptr = local_ptr + COUNTER_WORD_OFFSET + job * COUNTER_WORD_STRIDE
    count = tla.arch.load_bypass_dcache(slot_ptr) + 1
    for peer in tla.range(job, world, jobs):
        remote = tla_dist.shmem_ptr(sync.ptr + rank * COUNTER_WORD_STRIDE, peer)
        tla.arch.store_bypass_dcache(remote, count)
        peer_slot_ptr = local_ptr + peer * COUNTER_WORD_STRIDE
        value = tla.arch.load_bypass_dcache(peer_slot_ptr)
        # C++ GmSignalWaitBarrier 使用紧轮询；不额外插入退避。
        while value != count:
            value = tla.arch.load_bypass_dcache(peer_slot_ptr)
    tla.arch.store_bypass_dcache(slot_ptr, count)
    sync_aiv(all_aiv)


@tla.jit
def reset_region(
    target,
    rows: tla.Constexpr[int],
    columns: tla.Constexpr[int],
    zero_ptr,
    batch: tla.Constexpr[int],
    job,
    jobs,
):
    """ResetWorkspaceRegion<1>；Tensor 行尾验证 guard 不属于清零区间。"""
    if tla.const_expr(columns > 0 and rows > 0):
        total = rows * columns
        per_job = (total + jobs - 1) // jobs
        begin = job * per_job
        count = min(per_job, max(0, total - begin))
        position = tla.Int32(0)
        while position < count:
            index = begin + position
            row, column = index // columns, index % columns
            take = min(batch, min(count - position, columns - column))
            src = tla.make_tensor(
                tla.recast_ptr(zero_ptr, dtype=tla.Int32),
                tla.make_layout(
                    tla.make_shape(1, take),
                    tla.make_stride(take, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            dst = tla.make_tensor(
                target.ptr + row * target.origin_shape[1] + column,
                tla.make_layout(
                    tla.make_shape(1, take),
                    tla.make_stride(take, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(dst, src)
            position += take


@tla.jit
def reset_ready(
    count_ready,
    dispatch_ready,
    gmm1_ready,
    activation_ready,
    quant_ready,
    gmm2_ready,
    expanded,
    scratch,
    job,
    jobs,
    _layout,
    _plan,
    tag: tla.Constexpr[str],
):
    d = _layout.dispatch
    prepared = tla.flag("reset_prepared" + tag, tla.pipes.VECTOR, tla.pipes.MTE3, id=2)
    done = tla.flag("reset_done" + tag, tla.pipes.MTE3, tla.pipes.SCALAR, id=2)
    tla.set_flag(prepared)
    tla.wait_flag(prepared)
    zero = scratch + _plan.reset_offset
    reset_region(
        count_ready,
        _layout.aiv_jobs // 2,
        d.ready_words,
        zero,
        _plan.reset_elements,
        job,
        jobs,
    )
    reset_region(
        gmm1_ready,
        _layout.aiv_jobs // 2,
        d.ready_words,
        zero,
        _plan.reset_elements,
        job,
        jobs,
    )
    reset_region(
        dispatch_ready,
        d.experts_per_rank,
        d.ready_tiles * d.ready_words,
        zero,
        _plan.reset_elements,
        job,
        jobs,
    )
    reset_region(
        quant_ready,
        d.experts_per_rank,
        d.ready_tiles * d.ready_words,
        zero,
        _plan.reset_elements,
        job,
        jobs,
    )
    reset_region(
        gmm2_ready,
        d.experts_per_rank,
        d.ready_tiles * d.ready_words,
        zero,
        _plan.reset_elements,
        job,
        jobs,
    )
    if tla.const_expr(_layout.debug_intermediates):
        reset_region(
            activation_ready,
            d.experts_per_rank,
            d.ready_tiles * d.ready_words,
            zero,
            _plan.reset_elements,
            job,
            jobs,
        )
    if tla.const_expr(d.max_output < d.world * _layout.tokens * min(d.topk, d.experts_per_rank)):
        # 输出裁剪扩展：未返回的槽必须贡献零；正常无裁剪路径不增加清零工作。
        words = _layout.tokens * d.topk * d.hidden // 2
        raw = tla.make_tensor(
            tla.recast_ptr(expanded.ptr, dtype=tla.Int32),
            tla.make_layout(
                tla.make_shape(1, words),
                tla.make_stride(words, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        reset_region(raw, 1, words, zero, _plan.reset_elements, job, jobs)
    tla.set_flag(done)
    tla.wait_flag(done)
