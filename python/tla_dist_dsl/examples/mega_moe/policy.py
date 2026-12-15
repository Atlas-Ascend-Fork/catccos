# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""DeepEP forward.cpp 的 host 策略，供设备配置和独立 C++ 对照测试使用。"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from examples.mega_moe.constants import GMM_TILE_M, READY_WORDS, SMALL_BATCH_MAX_TOKENS, UB_BYTES


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def align_up(value, alignment):
    return ceil_div(value, alignment) * alignment


def default_m_groups_per_wave(
    hidden: int,
    intermediate: int,
    workers: int,
    tokens: int = 257,
    *,
    num_shared_experts: int = 0,
    experts_per_rank: int = 0,
) -> int:
    """Choose the routed M256 budget for a wave given the local shared workload."""
    if min(hidden, intermediate, workers) <= 0:
        raise ValueError("shape and workers must be positive")
    two_rounds = ceil_div(2 * workers, ceil_div(2 * intermediate, 256))
    if tokens <= SMALL_BATCH_MAX_TOKENS:
        groups = 2 * two_rounds
        if num_shared_experts and tokens >= workers:
            # Let AIV1 run shared tiles while AIC works through a larger group
            # of routed GMM1 slices before switching to their GMM2 consumers.
            groups = max(groups, min(experts_per_rank, 2 * workers))
        return groups
    return max(two_rounds, ceil_div(workers, ceil_div(hidden, 256)))


@dataclass(frozen=True)
class UnpermuteRowsLayout:
    hidden: int
    topk: int
    input_buffers: int = 0
    tokens_per_batch: int = 0

    @property
    def bf16_slot_bytes(self):
        return align_up(self.hidden * 2, 32)

    @property
    def fp32_slot_bytes(self):
        return align_up(self.hidden * 4, 32)

    @property
    def accumulator_offset(self):
        return (self.input_buffers + 1) * self.bf16_slot_bytes

    @property
    def weights_offset(self):
        return self.accumulator_offset + (self.input_buffers + 1) * self.fp32_slot_bytes

    @property
    def weight_bytes(self):
        return align_up(self.tokens_per_batch * self.topk * 4, 32)

    @property
    def scratch_bytes(self):
        return self.weights_offset + self.weight_bytes if self.tokens_per_batch else 0


def _unpermute_ub_partition(slot_bytes: int, topk: int, core_tokens: int, ub_bytes: int) -> tuple[int, int]:
    """按 UB 边界规划专家数据区和权重批次。"""
    base_tokens = 8192 // topk
    if base_tokens == 0:
        raise ValueError("topk must not exceed 8192")
    tokens_per_batch = min(base_tokens, core_tokens)
    weight_bytes = align_up(tokens_per_batch * topk * 4, 32)
    available_bytes = (ub_bytes - weight_bytes) // slot_bytes * slot_bytes
    # 用 2 到 6 组输入空间，另预留一组放结果和累加器。
    weights_offset = max(
        3 * slot_bytes, min(available_bytes, 7 * slot_bytes, (tokens_per_batch * topk + 1) * slot_bytes)
    )
    if base_tokens < core_tokens:
        budget = max(0, ub_bytes - weights_offset - 64)
        tokens_per_batch = max(tokens_per_batch, min(budget // (topk * 4), core_tokens))
    if weights_offset + align_up(tokens_per_batch * topk * 4, 32) > ub_bytes:
        raise ValueError("C++ Unpermute buffers do not fit in UB")
    return weights_offset, tokens_per_batch


def plan_unpermute_rows_layout(hidden, topk, core_tokens, ub_bytes=UB_BYTES) -> UnpermuteRowsLayout:
    """按行路径沿用 forward.cpp::UnpermuteConfig。"""
    layout = UnpermuteRowsLayout(hidden, topk)
    if core_tokens == 0:
        return layout
    slot_bytes = layout.bf16_slot_bytes + layout.fp32_slot_bytes
    weights_offset, tokens_per_batch = _unpermute_ub_partition(slot_bytes, topk, core_tokens, ub_bytes)
    return UnpermuteRowsLayout(hidden, topk, weights_offset // slot_bytes - 1, tokens_per_batch)


@dataclass(frozen=True)
class UnpermuteColsLayout:
    topk: int
    weights_offset: int = 0
    tokens_per_batch: int = 0
    chunk_columns: int = 0
    input_buffers: ClassVar[int] = 2

    @property
    def weight_bytes(self):
        return align_up(self.tokens_per_batch * self.topk * 4, 32)

    @property
    def scratch_bytes(self):
        return self.weights_offset + self.weight_bytes


def plan_unpermute_cols_layout(
    hidden: int, topk: int, core_tokens: int, ub_bytes: int = UB_BYTES, *, num_shared_experts: int = 0
) -> UnpermuteColsLayout:
    if core_tokens == 0:
        return UnpermuteColsLayout(topk)
    slot_bytes = align_up(hidden * 2, 32) + align_up(hidden * 4, 32)
    weights_offset, tokens_per_batch = _unpermute_ub_partition(slot_bytes, topk, core_tokens, ub_bytes)
    items = topk + num_shared_experts
    tile_bytes = UnpermuteColsLayout.input_buffers * items * 128 * 2
    chunk_columns = min(hidden, weights_offset // tile_bytes * 128)
    return UnpermuteColsLayout(topk, weights_offset, tokens_per_batch, chunk_columns)


_UnpermuteLayout = TypeVar("_UnpermuteLayout", UnpermuteRowsLayout, UnpermuteColsLayout)


@dataclass(frozen=True)
class UnpermuteConfig(Generic[_UnpermuteLayout]):
    full_job_count: int
    full: _UnpermuteLayout
    tail: _UnpermuteLayout

    @property
    def scratch_bytes(self):
        return max(self.full.scratch_bytes, self.tail.scratch_bytes)


def _plan_unpermute_config(
    tokens: int,
    jobs: int,
    make_layout: Callable[[int], _UnpermuteLayout],
) -> UnpermuteConfig[_UnpermuteLayout]:
    """把 Unpermute 的 token 分给各个 AIV。"""
    full = ceil_div(tokens, jobs)
    active = ceil_div(tokens, full)
    tail = tokens - (active - 1) * full
    return UnpermuteConfig(
        active if tail == full else active - 1,
        make_layout(full),
        make_layout(0 if tail == full else tail),
    )


def plan_unpermute_rows_config(tokens, hidden, topk, jobs) -> UnpermuteConfig[UnpermuteRowsLayout]:
    return _plan_unpermute_config(
        tokens,
        jobs,
        lambda core_tokens: plan_unpermute_rows_layout(hidden, topk, core_tokens),
    )


def plan_unpermute_cols_config(
    tokens: int, hidden: int, topk: int, jobs: int, *, num_shared_experts: int = 0
) -> UnpermuteConfig[UnpermuteColsLayout]:
    return _plan_unpermute_config(
        tokens,
        jobs,
        lambda core_tokens: plan_unpermute_cols_layout(
            hidden, topk, core_tokens, num_shared_experts=num_shared_experts
        ),
    )


@dataclass(frozen=True)
class InputLayout:
    routes_per_batch: int
    route_batches: int
    ring_buffers: int
    ring_bytes: int
    reset_elements: int
    record_bytes: int
    input_bytes: int
    accumulator_bytes: int

    @property
    def reset_offset(self):
        return 8 * self.routes_per_batch

    @property
    def reset_bytes(self):
        return align_up(self.reset_elements, 8) * 4

    @property
    def mx_offset(self):
        return self.reset_offset + self.reset_bytes

    @property
    def pack_offset(self):
        return self.mx_offset + 2048

    @property
    def ring_offset(self):
        return self.pack_offset + 2 * self.record_bytes + 2 * self.input_bytes

    @property
    def accumulator_offset(self):
        return self.ring_offset + self.ring_buffers * self.ring_bytes

    @property
    def scratch_bytes(self):
        return self.accumulator_offset + self.accumulator_bytes


@dataclass(frozen=True)
class InputConfig:
    extra_jobs: int
    extra: InputLayout
    base: InputLayout


def estimate_ready_flag_elements(max_output, local_experts, workers):
    """估算一张卡上的同步标志需要多少个 int32 元素。"""
    waves = ceil_div(max_output, GMM_TILE_M)
    wave_slots = waves * READY_WORDS
    return local_experts * (3 * wave_slots + READY_WORDS * workers) + READY_WORDS * workers


def plan_input_layout(
    capacity,
    topk,
    owned_experts,
    fixed,
    reset_elements,
    record_bytes,
    input_bytes,
    accumulator_bytes,
    ub_bytes=UB_BYTES,
):
    """给单个 AIV 规划 Route 阶段的 UB 缓冲。"""
    total = capacity * topk
    aligned = align_up(total, 256)
    items = min(aligned, 12288)
    batches = ceil_div(total, items)

    def slot_bytes(count):
        matched = ceil_div(count + topk - 1, topk)
        return align_up(matched * 4, 32)

    ring_bytes = slot_bytes(items)
    buffers = min(max(0, ub_bytes - fixed - 2 * items * 4) // ring_bytes, 6)
    pushes = batches * owned_experts
    if pushes > 0:
        buffers = min(buffers, pushes)
    buffers = max(2, buffers)
    if items < total:
        budget = max(0, ub_bytes - fixed - buffers * (32 + 2 * 4))
        ring_bits = ceil_div(buffers * 4 * 8, topk)
        expanded = min((budget * 8 // (2 * 4 * 8 + ring_bits)) // 256 * 256, aligned)
        if expanded > items:
            items, batches, ring_bytes = (
                expanded,
                ceil_div(total, expanded),
                slot_bytes(expanded),
            )
    layout = InputLayout(
        items,
        batches,
        buffers,
        ring_bytes,
        reset_elements,
        record_bytes,
        input_bytes,
        accumulator_bytes,
    )
    if layout.scratch_bytes > ub_bytes:
        raise ValueError("C++ SendMask buffers do not fit in UB")
    return layout


def plan_input_config(capacity, topk, world, local_experts, hidden, max_output, jobs, *, record_bytes):
    """沿用 C++ 的分批策略，环形槽只存放压缩后的路由索引。"""
    reset = min(ceil_div(estimate_ready_flag_elements(max_output, local_experts, jobs // 2), jobs), 2048)
    input_bytes = align_up(hidden, 128) * 2
    total_experts = world * local_experts
    accumulator = align_up(ceil_div(total_experts, jobs) * 4, 32)
    fixed = align_up(reset, 8) * 4 + 2048 + 2 * record_bytes + 2 * input_bytes + accumulator
    base, extra = divmod(total_experts, jobs)
    return InputConfig(
        extra,
        plan_input_layout(capacity, topk, base + 1, fixed, reset, record_bytes, input_bytes, accumulator),
        plan_input_layout(capacity, topk, base, fixed, reset, record_bytes, input_bytes, accumulator),
    )
