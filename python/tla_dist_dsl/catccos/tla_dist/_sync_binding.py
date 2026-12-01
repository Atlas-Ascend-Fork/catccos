# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""User ABI binder with one versioned internal physical state address."""

import struct
from dataclasses import dataclass
from catlass.base_dsl.jit_executor import ExecutionArgs
from ._sync_metadata import STATE_ABI
from ._sync_state import lookup


@dataclass(frozen=True)
class SyncExecutionArgs(ExecutionArgs):
    sync_state_abi: int = STATE_ABI
    sync_state_tail_bytes: int = 8

    def generate_launch_payload(self, launch_args):
        if self.sync_state_abi != STATE_ABI or self.sync_state_tail_bytes != 8:
            raise ValueError("unsupported internal UDMA state payload ABI")
        payload = super().generate_launch_payload(launch_args)
        if len(payload) % 8:
            raise ValueError("the user Host ABI payload is not aligned for its internal state tail")
        return payload + struct.pack("<Q", lookup().address)
