# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通用存储、同步与编译常量；阶段缓冲布局见 layouts.py。"""

SENTINEL = -1515870811
TASK_SENTINEL = SENTINEL
BYTE_SENTINEL = 0xA5
WEIGHT_SENTINEL = -91
OUTPUT_SENTINEL = -91.0
SMALL_BATCH_MAX_TOKENS = 256
UB_BYTES = 256 * 1024
READY_WORDS = 16  # mega_moe_constants.hpp::INT_CACHELINE，64B
COUNT_STATUS_BYTES = 256
FLOAT32_MAX = float.fromhex("0x1.fffffep+127")

COMPILE_OPTIONS = {"options": "--cce-disable-asc-reserved-ubuf --cce-disable-vf-stack-reserved-ubuf"}
