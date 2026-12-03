# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pinned read-only SHMEM state and shared synchronization resource contract."""

import json
from pathlib import Path

CONTRACT = json.loads(Path(__file__).with_suffix(".json").read_text())
RESOURCE_ABI = CONTRACT["resource_abi"]
STATE_ABI = 1
MTE_OFFSET = CONTRACT["mte_offset"]
MTE_BYTES = CONTRACT["mte_bytes"]
MTE_EVENT = CONTRACT["mte_event"]


def exact(value, expected):
    """Actual class identity, including objects which override __class__."""
    actual = type(value)
    return isinstance(value, expected) and actual is expected
