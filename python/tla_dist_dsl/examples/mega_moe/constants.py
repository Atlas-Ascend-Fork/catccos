# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通用存储、同步与编译常量；阶段缓冲布局见 layouts.py。"""

SENTINEL = -1515870811
BYTE_SENTINEL = 0xA5
WEIGHT_SENTINEL = -91
OUTPUT_SENTINEL = -91.0
SMALL_BATCH_MAX_TOKENS = 256
GMM_TILE_M = 256
UB_BYTES = 256 * 1024
READY_WORDS = 16  # mega_moe_constants.hpp::INT_CACHELINE，64B
GMM2_ISSUED_WORD = 1  # gmm1_ready 每核槽的第 0/1 字分别存 GMM1/GMM2 issued

# 共享专家完成计数位于 count_ready[0, 1:4]，随 count_ready 每轮清零。
SHARED_GMM1_DONE_WORD = 1
SHARED_ACTIVATION_DONE_WORD = 2
SHARED_GMM2_DONE_WORD = 3

# A8W4BufferPlan
L1_BYTES = 512 * 1024
L1_A_SLOTS = 3
L1_B_SLOTS = 4
L1_SCALE_SLOTS = 2
L1_STAGE_BYTES = 64 * 1024
L1_SCALE_BYTES = 16 * 1024
L1_B_BASE = L1_A_SLOTS * L1_STAGE_BYTES
L1_SCALE_A_BASE = L1_B_BASE + L1_B_SLOTS * L1_STAGE_BYTES
L1_SCALE_B_BASE = L1_SCALE_A_BASE + L1_SCALE_SLOTS * L1_SCALE_BYTES
L0_STAGE_BYTES = 32 * 1024

# route_counts 的 Int32 编码由高位 epoch 和低位计数组成。
ROUTE_COUNT_BITS = 24
ROUTE_COUNT_MASK = (1 << ROUTE_COUNT_BITS) - 1
ROUTE_EPOCH_MASK = (1 << (32 - ROUTE_COUNT_BITS)) - 1
COUNT_STATUS_BYTES = 256
FLOAT32_MAX = float.fromhex("0x1.fffffep+127")

COMPILE_OPTIONS = {"options": "--cce-disable-asc-reserved-ubuf --cce-disable-vf-stack-reserved-ubuf"}

# Ascend 950 GM address bits [63:60] encode NORMAL_LAST_VICTIM for MTE2 reads.
ACTIVATION_L2_HINT = 1 << 60
