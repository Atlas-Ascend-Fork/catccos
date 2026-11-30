# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""DeepEP forward.cpp 的 host 策略，供设备配置和独立 C++ 对照测试使用。"""

from dataclasses import dataclass

from examples.mega_moe.constants import READY_WORDS, UB_BYTES


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def align_up(value, alignment):
    return ceil_div(value, alignment) * alignment


@dataclass(frozen=True)
class UnpermuteLayout:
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


def unpermute_config(hidden, topk, core_tokens, ub=UB_BYTES):
    """逐式对应 forward.cpp::UnpermuteConfig。"""
    if core_tokens == 0:
        return UnpermuteLayout(hidden, topk)
    base_tokens = 8192 // topk
    if base_tokens == 0:
        raise ValueError("topk must not exceed 8192")
    batch = min(base_tokens, core_tokens)
    slot_bytes = align_up(hidden * 2, 32) + align_up(hidden * 4, 32)
    weights = align_up(batch * topk * 4, 32)
    inputs = max(2, min(6, max(0, ub - weights - slot_bytes) // slot_bytes))
    inputs = max(2, min(inputs, batch * topk))
    if base_tokens < core_tokens:
        budget = max(0, ub - (inputs + 1) * slot_bytes - 64)
        batch = max(batch, min(budget // (topk * 4), core_tokens))
    plan = UnpermuteLayout(hidden, topk, inputs, batch)
    if plan.scratch_bytes > ub:
        raise ValueError("C++ Unpermute buffers do not fit in UB")
    return plan


@dataclass(frozen=True)
class UnpermuteConfig:
    full_job_count: int
    full: UnpermuteLayout
    tail: UnpermuteLayout

    @property
    def scratch_bytes(self):
        return max(self.full.scratch_bytes, self.tail.scratch_bytes)


def unpermute_configs(tokens, hidden, topk, jobs):
    """forward.cpp::SetUnpermuteConfigs；尾部空核不生成工作。"""
    full = ceil_div(tokens, jobs)
    active = ceil_div(tokens, full)
    tail = tokens - (active - 1) * full
    return UnpermuteConfig(
        active if tail == full else active - 1,
        unpermute_config(hidden, topk, full),
        unpermute_config(hidden, topk, 0 if tail == full else tail),
    )


@dataclass(frozen=True)
class InputLayout:
    route_items: int
    route_batches: int
    ring_buffers: int
    ring_bytes: int
    reset_elements: int
    record_bytes: int
    input_bytes: int
    accumulator_bytes: int

    @property
    def reset_offset(self):
        return 8 * self.route_items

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


def host_flag_elements(max_output, local_experts, workers):
    """forward.cpp::HostFlagElements，无共享专家、A8W4、COMBINE_NO_QUANT。"""
    waves = ceil_div(max_output, 256)
    wave_slots = waves * READY_WORDS
    return local_experts * (3 * wave_slots + READY_WORDS * workers) + READY_WORDS * workers


def send_mask_config(
    capacity,
    topk,
    owned_experts,
    fixed,
    reset_elements,
    hidden,
    accumulator_bytes,
    ub=UB_BYTES,
):
    total = capacity * topk
    aligned = align_up(total, 256)
    items = min(aligned, 12288)
    batches = ceil_div(total, items)

    def slot_bytes(count):
        matched = ceil_div(count + topk - 1, topk)
        return count // 8 + align_up(matched * 4, 32)

    ring_bytes = slot_bytes(items)
    buffers = min(max(0, ub - fixed - 2 * items * 4) // ring_bytes, 6)
    pushes = batches * owned_experts
    if pushes > 0:
        buffers = min(buffers, pushes)
    buffers = max(2, buffers)
    if items < total:
        budget = max(0, ub - fixed - buffers * (32 + 2 * 4))
        ring_bits = buffers + ceil_div(buffers * 4 * 8, topk)
        expanded = min((budget * 8 // (2 * 4 * 8 + ring_bits)) // 256 * 256, aligned)
        if expanded > items:
            items, batches, ring_bytes = (
                expanded,
                ceil_div(total, expanded),
                slot_bytes(expanded),
            )
    config = InputLayout(
        items,
        batches,
        buffers,
        ring_bytes,
        reset_elements,
        align_up(hidden, 256) + align_up(ceil_div(hidden, 32), 32),
        align_up(hidden, 128) * 2,
        accumulator_bytes,
    )
    if config.scratch_bytes > ub:
        raise ValueError("C++ SendMask buffers do not fit in UB")
    return config


def input_configs(capacity, topk, world, local_experts, hidden, max_output, jobs):
    """forward.cpp::SetSendMaskConfigs 和 SendAndQuantBuffInit 共用布局。"""
    reset = min(ceil_div(host_flag_elements(max_output, local_experts, jobs // 2), jobs), 2048)
    record = align_up(hidden, 256) + align_up(ceil_div(hidden, 32), 32)
    input_bytes = align_up(hidden, 128) * 2
    total_experts = world * local_experts
    accumulator = align_up(ceil_div(total_experts, jobs) * 4, 32)
    fixed = align_up(reset, 8) * 4 + 2048 + 2 * record + 2 * input_bytes + accumulator
    base, extra = divmod(total_experts, jobs)
    return InputConfig(
        extra,
        send_mask_config(capacity, topk, base + 1, fixed, reset, hidden, accumulator),
        send_mask_config(capacity, topk, base, fixed, reset, hidden, accumulator),
    )
