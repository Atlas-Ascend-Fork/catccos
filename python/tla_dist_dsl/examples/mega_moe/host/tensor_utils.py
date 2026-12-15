# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 侧的 TLA tensor 封装和 AIC group 数查询。"""

from __future__ import annotations

import catccos  # noqa: F401

# isort: split
from catlass import tla


def get_block_num(block_num: int, device: int = 0) -> int:
    """返回 launch 的 ``block_num``，即 AIC group 数；``-1`` 表示使用设备的全部 cube core。"""
    import torch

    if isinstance(block_num, bool) or not isinstance(block_num, int) or block_num < -1 or block_num == 0:
        raise ValueError("block_num must be -1 (all cube cores) or a positive integer")
    available = int(torch.npu.get_device_properties(int(device)).cube_core_num)
    workers = available if block_num == -1 else int(block_num)
    if workers > available:
        raise ValueError(f"block-num must be 1..{available} or -1")
    return workers


def create_tla_tensor(tensor):
    """把设备上的 torch tensor 包装成布局动态的 RowMajor TLA tensor。"""
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor).mark_layout_dynamic()


def fake_tensor(dtype, rows: int, columns: int):
    """离线编译用的二维假 tensor，形状与对应的真实工作区一致。"""
    fake = tla.make_fake_tensor(
        dtype,
        (rows, columns),
        (columns, 1),
        origin_shape=(rows, columns),
        coord=(0, 0),
        layout_tag=tla.arch.RowMajor,
    )
    return fake.mark_layout_dynamic()


def fake_vector(dtype, length: int):
    """一维假 tensor，例如按 token、slot 展平的 top-k ID。"""
    fake = tla.make_fake_tensor(dtype, (length,), (1,), layout_tag=tla.arch.RowMajor)
    return fake.mark_layout_dynamic()
