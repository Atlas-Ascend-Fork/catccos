#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# A bare wait returns zero even when a rank fails. Reap all ranks before
# reusing their devices or output files, and return the first failure.
wait_for_ranks() {
    local -a pids=("$@")
    local rank rc status=0
    for rank in "${!pids[@]}"; do
        wait "${pids[rank]}" || {
            rc=$?
            echo "[ERROR] Rank $rank exited with status $rc" >&2
            if (( status == 0 )); then
                status=$rc
            fi
        }
    done
    return "$status"
}
