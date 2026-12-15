# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从模型形状和启动参数生成 FusedLayout；默认值与命令行入口一致。"""

from __future__ import annotations

from examples.mega_moe.constants import FLOAT32_MAX
from examples.mega_moe.layouts import FusedLayout


def mega_moe_layout(
    *,
    world: int,
    tokens: int,
    hidden: int,
    intermediate: int,
    experts_per_rank: int,
    topk: int,
    workers: int,
    num_shared_experts: int = 0,
    clamp_limit: float = FLOAT32_MAX,
    capacity: int | None = None,
    max_output: int | None = None,
    m_groups_per_wave: int | None = None,
    ranks_per_node: int = 0,
    debug_intermediates: bool = False,
) -> FusedLayout:
    """生成 kernel 与 host 共用的一份 :class:`FusedLayout`。

    ``workers`` 是 AIC group 数。``capacity`` 默认等于实际 token 数；``max_output`` 默认能容纳所有
    token 都路由到本卡专家。省略 ``m_groups_per_wave`` 时由 ``FusedLayout`` 计算。
    ``debug_intermediates`` 只供功能回归导出中间结果，性能测试保持 ``False``。
    """
    if capacity is None:
        capacity = tokens
    if max_output is None:
        max_output = world * capacity * min(topk, experts_per_rank)
    return FusedLayout(
        world=world,
        experts_per_rank=experts_per_rank,
        num_shared_experts=num_shared_experts,
        topk=topk,
        capacity=capacity,
        hidden=hidden,
        max_output=max_output,
        m_groups_per_wave=m_groups_per_wave,
        ranks_per_node=ranks_per_node,
        intermediate=intermediate,
        tokens=tokens,
        clamp_limit=clamp_limit,
        aiv_jobs=workers * 2,
        debug_intermediates=debug_intermediates,
    )
