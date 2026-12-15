# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""按 metadata 将专家输出整行回传到对应 rank。"""

from dataclasses import dataclass
from typing import Any

from catccos import tla_dist

# isort: split
from catlass import tla

from examples.mega_moe import protocol
from examples.mega_moe.layouts import CombineLayout


@dataclass(frozen=True)
class CombineEvents:
    ub_loaded: tuple[Any, Any]
    ub_free: tuple[Any, Any]


@tla.jit
def begin_combine(events: CombineEvents):
    for slot in tla.range_constexpr(2):
        tla.set_flag(events.ub_free[slot])


@tla.jit
def end_combine(events: CombineEvents):
    for slot in tla.range_constexpr(2):
        tla.wait_flag(events.ub_free[slot])


@tla.jit
def send_rows(
    gmm2_output: tla.Tensor,
    metadata: tla.Tensor,
    expanded: tla.Tensor,
    scratch: tla.Pointer,
    begin,
    count,
    ub_slot,
    events: CombineEvents,
    _layout: CombineLayout,
):
    """跨 slice 保留两个 BF16 行槽，由 Scalar 读取三项 metadata。"""
    width = _layout.hidden
    for row in tla.range(0, count, 1):
        index = (begin + row).to(tla.Int64) * tla.Int64(8)
        pe = tla.arch.load_bypass_dcache(metadata.ptr_with_coord + index)
        token = tla.arch.load_bypass_dcache(metadata.ptr_with_coord + (index + tla.Int64(1)))
        topk_slot = tla.arch.load_bypass_dcache(metadata.ptr_with_coord + (index + tla.Int64(2)))
        protocol.wait_event(ub_slot, events.ub_free)
        ub = tla.make_tensor(
            tla.recast_ptr(scratch, dtype=tla.BFloat16) + ub_slot * width,
            tla.make_layout(
                tla.make_shape(1, width),
                tla.make_stride(width, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        src = tla.make_tensor(
            gmm2_output.ptr + (begin + row).to(tla.Int64) * tla.Int64(width),
            tla.make_layout(
                tla.make_shape(1, width),
                tla.make_stride(width, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(ub, src)
        protocol.set_event(ub_slot, events.ub_loaded)
        protocol.wait_event(ub_slot, events.ub_loaded)
        dst = tla.make_tensor(
            expanded.ptr + (token.to(tla.Int64) * tla.Int64(_layout.topk) + topk_slot.to(tla.Int64)) * tla.Int64(width),
            tla.make_layout(
                tla.make_shape(1, width),
                tla.make_stride(width, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla_dist.put_nbi(dst, ub, pe, tla_dist.params.MTERemoteCopyParams())
        protocol.set_event(ub_slot, events.ub_free)
        ub_slot = (ub_slot + 1) % _layout.combine_buffers
    return ub_slot
