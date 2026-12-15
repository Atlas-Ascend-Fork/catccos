# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""完整 MegaMoE 的布局统一入口；host 缓冲规划类型在 policy 中定义并在此重导出。"""

from __future__ import annotations

from dataclasses import dataclass

import catccos  # noqa: F401

# isort: split
from catlass import tla

from examples.mega_moe import policy
from examples.mega_moe.constants import (
    COUNT_STATUS_BYTES,
    FLOAT32_MAX,
    GMM_TILE_M,
    READY_WORDS,
    ROUTE_COUNT_MASK,
    SMALL_BATCH_MAX_TOKENS,
    UB_BYTES,
)
from examples.mega_moe.policy import (
    InputConfig,
    InputLayout,
    UnpermuteColsLayout,
    UnpermuteConfig,
    UnpermuteRowsLayout,
    align_up,
    ceil_div,
    default_m_groups_per_wave,
)

__all__ = (
    "ActivationLayout",
    "CombineLayout",
    "DispatchLayout",
    "FusedLayout",
    "GmmLayout",
    "InputConfig",
    "InputLayout",
    "PackLayout",
    "UnpermuteColsLayout",
    "UnpermuteConfig",
    "UnpermuteRowsLayout",
    "make_a8w4_k_plan",
)


def _require_positive_int(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class PackLayout:
    """FP8 token 与 E8M0 scale 的打包格式，尺寸由 hidden 特化。"""

    # hidden 参与编译期特化，B/capacity 来自 tensor 元数据。
    hidden: tla.Constexpr[int] = 7168

    def __post_init__(self) -> None:
        _require_positive_int(self.hidden, "hidden")
        if 2 * self.stage_bytes > 192 * 1024:
            raise ValueError("the two packing records must fit in 192 KiB of UB")

    @property
    def scale_bytes(self) -> int:
        """每 32 个 FP8 元素对应一个 E8M0 字节。"""
        return ceil_div(self.hidden, 32)

    @property
    def data_bytes(self) -> int:
        """256B 对齐的数据区长度，也是 scale 偏移。"""
        return align_up(self.hidden, 256)

    @property
    def record_bytes(self) -> int:
        """含对齐 padding 的 GM 记录长度。"""
        return self.data_bytes + align_up(self.scale_bytes, 32)

    @property
    def stage_bytes(self) -> int:
        """256B 对齐的 UB 分配长度，覆盖完整尾向量。"""
        return align_up(self.record_bytes, 256)


@dataclass(frozen=True)
class DispatchLayout:
    """Route、Count/Prefix 与 Dispatch 的布局和 UB 预算。"""

    world: tla.Constexpr[int] = 2
    experts_per_rank: tla.Constexpr[int] = 5
    topk: tla.Constexpr[int] = 2
    capacity: tla.Constexpr[int] = 516
    hidden: tla.Constexpr[int] = 7168
    max_output: tla.Constexpr[int] = 2052
    m_groups_per_wave: tla.Constexpr[int] = 2
    ranks_per_node: tla.Constexpr[int] = 0

    tokens: tla.Constexpr[int] = 0
    decode: tla.Constexpr[bool] = False
    ub_bytes: tla.Constexpr[int] = UB_BYTES

    def __post_init__(self) -> None:
        for name in (
            "world",
            "experts_per_rank",
            "topk",
            "capacity",
            "hidden",
            "m_groups_per_wave",
        ):
            _require_positive_int(getattr(self, name), name)
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or not 0 <= self.tokens <= self.capacity:
            raise ValueError("dispatch tokens must be in [0, capacity]")
        if self.world > 8:
            raise ValueError("MegaMoE supports world sizes up to 8")
        if self.decode and self.tokens == 0:
            raise ValueError("decode dispatch requires positive tokens")
        for name in ("max_output", "ranks_per_node"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 1 << 31:
                raise ValueError(f"{name} must be a nonnegative int32 value")
        if self.topk > self.total_experts:
            raise ValueError("topk must not exceed the global expert count")
        if self.capacity > ROUTE_COUNT_MASK or self.total_experts * self.capacity >= 1 << 31:
            raise ValueError("capacity/count and the complete prefix must fit int32")
        if self.capacity * self.topk >= 1 << 31:
            raise ValueError("flattened top-k indices must fit int32")
        if 0 < self.ranks_per_node < self.world and self.world % self.ranks_per_node != 0:
            raise ValueError("ranks_per_node must divide world")
        if self.route_scratch_bytes > 192 * 1024:
            raise ValueError("route buffers must fit in 192 KiB of UB")
        if self.count_scratch_bytes > UB_BYTES:
            raise ValueError("count/prefix buffers must fit in UB")
        if self.dispatch_total_bytes > self.ub_bytes:
            raise ValueError("dispatch buffers must fit in the shared UB")

    @property
    def rank_shift(self) -> int:
        return self.world.bit_length() - 1

    @property
    def count_rank_stride(self) -> int:
        return align_up(self.experts_per_rank, 8)

    @property
    def count_shape(self) -> tuple[int, int]:
        if self.decode:
            return self.world + 1, self.count_rank_stride
        return self.experts_per_rank + 1, self.world

    @property
    def route_rows(self) -> int:
        return self.total_experts + 1

    @property
    def pack(self) -> PackLayout:
        return PackLayout(self.hidden)

    @property
    def scale_bytes(self) -> int:
        return self.pack.scale_bytes

    @property
    def data_bytes(self) -> int:
        return self.pack.data_bytes

    @property
    def record_bytes(self) -> int:
        return self.pack.record_bytes

    @property
    def output_scale_bytes(self) -> int:
        # MX scale 按字节成对存储，奇数个 scale 后补零。
        return ceil_div(self.hidden, 64) * 2

    @property
    def total_experts(self) -> int:
        return self.world * self.experts_per_rank

    @property
    def expert_count_bytes(self) -> int:
        """Route、Count 和 Dispatch 共用的本地专家计数缓冲，按 32B 对齐。"""
        return align_up(self.experts_per_rank * 4, 32)

    @property
    def route_scratch_bytes(self) -> int:
        return 1024 + self.prefix_bytes + self.expert_count_bytes

    @property
    def count_scratch_bytes(self) -> int:
        return (
            self.prefix_bytes
            + self.expert_count_bytes
            + COUNT_STATUS_BYTES
            + (self.world * self.count_rank_stride * 4 if self.decode else 0)
        )

    @property
    def slot_elements(self) -> int:
        return align_up(self.capacity, 8)

    @property
    def prefix_elements(self) -> int:
        return self.total_experts

    @property
    def prefix_stride(self) -> int:
        return align_up(self.prefix_elements, 8) + 8

    @property
    def expert_stride(self) -> int:
        return align_up(self.experts_per_rank, 8) + 8

    @property
    def prefix_bytes(self) -> int:
        """Count 计数和前缀扫描共用的 32B 对齐缓冲大小。"""
        return align_up(self.prefix_elements * 4, 32)

    @property
    def ready_tiles(self) -> int:
        return ceil_div(self.max_output, GMM_TILE_M)

    @property
    def ready_stride(self) -> int:
        return (self.ready_tiles + 1) * self.ready_words

    @property
    def ready_words(self) -> int:
        return READY_WORDS

    @property
    def output_rows(self) -> int:
        return self.max_output + 3

    @property
    def dispatch_fixed_bytes(self) -> int:
        return self.prefix_bytes + self.expert_count_bytes

    @property
    def _dispatch_slot_bytes(self) -> int:
        return self.record_bytes + 32

    @property
    def dispatch_buffer_count(self) -> int:
        items = min(align_up(self.capacity, 256), 12288)
        budget = min(UB_BYTES - items * 4, self.ub_bytes) - self.dispatch_fixed_bytes
        return max(2, min(6, budget // self._dispatch_slot_bytes))

    @property
    def _dispatch_ring_bytes(self) -> int:
        return self.dispatch_buffer_count * self._dispatch_slot_bytes

    @property
    def route_batch_bytes(self) -> int:
        # Dispatch reads route IDs directly from GM, so this reservation can
        # shrink when the shared UB needs more room for the other stages.
        available = min(self.ub_bytes, UB_BYTES) - self.dispatch_fixed_bytes - self._dispatch_ring_bytes
        return min(align_up(self.capacity, 256) * 4, max(0, available) // 1024 * 1024)

    @property
    def copy_offset(self) -> int:
        return self.prefix_bytes + self.route_batch_bytes

    @property
    def dispatch_scratch_bytes(self) -> int:
        return self.route_batch_bytes + self._dispatch_ring_bytes + self.expert_count_bytes

    @property
    def dispatch_total_bytes(self) -> int:
        return self.prefix_bytes + self.dispatch_scratch_bytes


@dataclass(frozen=True)
class GmmLayout:
    """共用 A8W4 投影的 K/N 维度；FP4 NZ 权重为 [K/32,N/16,16,16 bytes]。"""

    experts: tla.Constexpr[int]
    k: tla.Constexpr[int]
    n: tla.Constexpr[int]

    def __post_init__(self) -> None:
        for name in ("experts", "k", "n"):
            _require_positive_int(getattr(self, name), name)
        if self.k % 64 or self.n % 64:
            raise ValueError("k and n must be divisible by 64")
        if self.weight_bytes >= 1 << 31:
            raise ValueError("weight size must fit int32")

    @property
    def tile_n(self) -> int:
        """路由投影的 N 轴 tile 宽度，GMM1 的 gate 和 up 合计 256 列。"""
        return 256

    @property
    def tiles_per_m(self) -> int:
        return ceil_div(self.n, self.tile_n)

    @property
    def weight_bytes(self) -> int:
        return self.k * self.n // 2

    @property
    def weight_stride(self) -> int:
        return self.weight_bytes + 256

    @property
    def scale_groups(self) -> int:
        return self.k // 32

    @property
    def weight_scale_stride(self) -> int:
        return self.n * self.scale_groups + 256


@tla.jit
def make_a8w4_k_plan(rows):
    l1_tile_k, l1b_tile_n, l0_tile_k = tla.Int32(256), tla.Int32(256), tla.Int32(128)
    if rows <= 128:
        l1_tile_k, l1b_tile_n, l0_tile_k = tla.Int32(512), tla.Int32(128), tla.Int32(256)
    return l1_tile_k, l1b_tile_n, l0_tile_k


@dataclass(frozen=True)
class ActivationLayout:
    """SwiGLU/MX 量化的 UB 布局。"""

    tile_rows: tla.Constexpr[int] = GMM_TILE_M
    tile_columns: tla.Constexpr[int] = 256

    def __post_init__(self) -> None:
        if self.scratch_bytes > UB_BYTES:
            raise ValueError("activation tile buffers must fit in 256 KiB UB")

    @property
    def tile_elements(self) -> int:
        return self.tile_rows * self.tile_columns

    @property
    def input_bytes(self) -> int:
        return 2 * self.tile_elements

    @property
    def up_offset(self) -> int:
        # gate/activation 共用起点 0，up/FP8 共用第二个输入槽。
        return self.input_bytes

    @property
    def quant_offset(self) -> int:
        return self.up_offset

    @property
    def scale_groups(self) -> int:
        return self.tile_elements // 32

    @property
    def scale_bytes(self) -> int:
        return self.scale_groups  # 紧凑 E8M0，每组一字节。

    @property
    def scale_offset(self) -> int:
        return self.quant_offset + self.tile_elements

    @property
    def max_exp_offset(self) -> int:
        return self.scale_offset + self.scale_bytes

    @property
    def reciprocal_offset(self) -> int:
        return self.max_exp_offset + 2 * self.scale_groups

    @property
    def quant_scratch_bytes(self) -> int:
        """MX 量化的 UB 占用上界，包含 FP8、scale 和指数临时区。"""
        return self.reciprocal_offset + 2 * self.scale_groups

    @property
    def scratch_bytes(self) -> int:
        """SwiGLU 与 MX 量化分时复用 UB 后的整体占用上界。"""
        return max(self.up_offset + self.input_bytes, self.quant_scratch_bytes)


@dataclass(frozen=True)
class CombineLayout:
    """结果回传和 Unpermute 的独立布局，不依赖其他阶段配置。"""

    hidden: tla.Constexpr[int] = 576
    tokens: tla.Constexpr[int] = 513
    topk: tla.Constexpr[int] = 2
    aiv_jobs: tla.Constexpr[int] = 6
    num_shared_experts: tla.Constexpr[int] = 0

    def __post_init__(self):
        for name in ("hidden", "tokens", "topk", "aiv_jobs"):
            _require_positive_int(getattr(self, name), name)
        if type(self.num_shared_experts) is not int or not 0 <= self.num_shared_experts <= 8:
            raise ValueError("num_shared_experts must be an integer in [0, 8]")
        if self.hidden % 64:
            raise ValueError("hidden must be divisible by 64")
        if self.tokens * self.topk * self.hidden >= 1 << 31:
            raise ValueError("expanded combine element count must fit int32")
        if self.unpermute_plan.scratch_bytes > UB_BYTES:
            raise ValueError("Unpermute buffers must fit in 256 KiB UB")

    @property
    def combine_buffers(self):
        return 2

    @property
    def scratch_bytes(self):
        return self.combine_buffers * self.hidden * 2

    @property
    def expanded_rows(self):
        return self.tokens * self.topk + 3

    @property
    def unpermute_rows(self) -> UnpermuteConfig[UnpermuteRowsLayout]:
        return policy.plan_unpermute_rows_config(self.tokens, self.hidden, self.topk, self.aiv_jobs)

    @property
    def unpermute_cols(self) -> UnpermuteConfig[UnpermuteColsLayout]:
        return policy.plan_unpermute_cols_config(
            self.tokens, self.hidden, self.topk, self.aiv_jobs, num_shared_experts=self.num_shared_experts
        )

    @property
    def unpermute_plan(self) -> UnpermuteConfig[UnpermuteRowsLayout] | UnpermuteConfig[UnpermuteColsLayout]:
        if self.hidden % 128 == 0:
            columns = self.unpermute_cols
            if all(plan.chunk_columns >= 128 for plan in (columns.full, columns.tail) if plan.tokens_per_batch):
                return columns
        return self.unpermute_rows

    @property
    def use_col_tiles(self) -> bool:
        return isinstance(self.unpermute_plan.full, UnpermuteColsLayout)


@dataclass(frozen=True)
class FusedLayout:
    """完整 MegaMoE 的共用配置；各阶段布局从同一份参数派生。"""

    world: tla.Constexpr[int] = 2
    experts_per_rank: tla.Constexpr[int] = 5
    topk: tla.Constexpr[int] = 2
    capacity: tla.Constexpr[int] = 516
    hidden: tla.Constexpr[int] = 576
    max_output: tla.Constexpr[int] = 2052
    m_groups_per_wave: tla.Constexpr[int] = None
    ranks_per_node: tla.Constexpr[int] = 0
    intermediate: tla.Constexpr[int] = 384
    tokens: tla.Constexpr[int] = 513
    clamp_limit: tla.Constexpr[float] = FLOAT32_MAX
    aiv_jobs: tla.Constexpr[int] = 6
    debug_intermediates: tla.Constexpr[bool] = False
    num_shared_experts: tla.Constexpr[int] = 0

    def __post_init__(self):
        if not 0 < self.clamp_limit <= FLOAT32_MAX:
            raise ValueError("clamp_limit must be positive and fit finite float32")
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or not 0 < self.tokens <= self.capacity:
            raise ValueError("actual tokens must be in [1, capacity]")
        _require_positive_int(self.aiv_jobs, "aiv_jobs")
        if self.aiv_jobs % 2:
            raise ValueError("aiv_jobs must be even (two AIVs per block)")
        _require_positive_int(self.intermediate, "intermediate")
        _require_positive_int(self.hidden, "hidden")
        if self.hidden % 64 or self.intermediate % 128:
            raise ValueError("hidden must be divisible by 64 and intermediate by 128")
        if self.m_groups_per_wave is None:
            budget = default_m_groups_per_wave(
                self.hidden,
                self.intermediate,
                self.aiv_jobs // 2,
                self.tokens,
                num_shared_experts=self.num_shared_experts,
                experts_per_rank=self.experts_per_rank,
            )
            object.__setattr__(self, "m_groups_per_wave", budget)
        dispatch = self.dispatch
        if self.m_groups_per_wave >= 1 << 22:
            raise ValueError("wave budget must fit int32")
        if self.hidden > 8192:
            raise ValueError("C++ A8W4 input hidden must not exceed 8192")
        if not isinstance(self.debug_intermediates, bool):
            raise ValueError("debug_intermediates must be a bool")  # noqa: TRY004
        _ = self.gmm1, self.gmm2
        if self.activation.scratch_bytes + dispatch.count_scratch_bytes > UB_BYTES:
            raise ValueError("resident count/prefix buffers must fit in UB")
        if self.max_output * 2 * self.intermediate >= 1 << 31:
            raise ValueError("GMM1 output element count must fit int32")
        if dispatch.output_rows * self.hidden >= 1 << 31:
            raise ValueError("GMM2 output element count must fit int32")
        if self.num_shared_experts * self.tokens * max(self.hidden, 2 * self.intermediate) >= 1 << 31:
            raise ValueError("shared expert workspace element counts must fit int32")
        # 输入布局在 host 侧检查 Pack、Route 与 Reset 共用的 UB 预算。
        _ = self.input_config

    @property
    def decode(self) -> bool:
        return self.tokens <= SMALL_BATCH_MAX_TOKENS

    @property
    def dispatch(self) -> DispatchLayout:
        return DispatchLayout(
            world=self.world,
            experts_per_rank=self.experts_per_rank,
            topk=self.topk,
            capacity=self.capacity,
            hidden=self.hidden,
            max_output=self.max_output,
            m_groups_per_wave=self.m_groups_per_wave,
            ranks_per_node=self.ranks_per_node,
            tokens=self.tokens,
            decode=self.decode,
            ub_bytes=UB_BYTES - self.activation.scratch_bytes - self.combine.scratch_bytes,
        )

    @property
    def gmm1_tile_n(self) -> int:
        return self.gmm1.tile_n // 2

    @property
    def gmm1(self) -> GmmLayout:
        return GmmLayout(self.experts_per_rank, k=self.hidden, n=2 * self.intermediate)

    @property
    def gmm2(self) -> GmmLayout:
        return GmmLayout(self.experts_per_rank, k=self.intermediate, n=self.hidden)

    @property
    def activation(self) -> ActivationLayout:
        return ActivationLayout(tile_rows=GMM_TILE_M, tile_columns=self.gmm1_tile_n)

    @property
    def combine(self) -> CombineLayout:
        return CombineLayout(self.hidden, self.tokens, self.topk, self.aiv_jobs, self.num_shared_experts)

    @property
    def combine_offset(self) -> int:
        return self.activation.scratch_bytes + self.dispatch.dispatch_total_bytes

    @property
    def input_config(self) -> InputConfig:
        return policy.plan_input_config(
            self.capacity,
            self.topk,
            self.world,
            self.experts_per_rank,
            self.hidden,
            self.max_output,
            self.aiv_jobs,
            record_bytes=PackLayout(self.hidden).record_bytes,
        )

    @property
    def gmm2_lag(self):
        # MegaMoeA8W4Wave::ProcessMoeExpertStages，使用实际 B 而非 capacity。
        return self.tokens >= 512
