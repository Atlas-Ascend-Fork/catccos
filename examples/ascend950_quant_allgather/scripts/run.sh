#!/bin/bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
CURRENT_DIR=$(pwd)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_ROOT=$( dirname $( dirname $(dirname "$SCRIPT_DIR")))
UTILS_PATH=${PROJECT_ROOT}/examples/utils
source "${UTILS_PATH}/wait_for_ranks.sh" || exit 1
CSV_FILE="${SCRIPT_DIR}/test_shapes.csv"

source $PROJECT_ROOT/3rdparty/shmem/install/set_env.sh || {
    echo "[ERROR] Running set_env.sh in $PROJECT_ROOT/3rdparty/shmem/install failed."
    exit 1
}

IFS=',' read -ra DEVICE_ID_LIST <<< "$1"
RANK_SIZE=${#DEVICE_ID_LIST[@]}
if [ $RANK_SIZE -gt 8 ]; then
    echo "Rank size is illegal"
    exit 1
fi

cd ${PROJECT_ROOT}/examples/ascend950_quant_allgather/
DATA_DIR=`realpath ./out`
echo "DATA_DIR: $DATA_DIR"
EXEC_BIN=${PROJECT_ROOT}/build/bin/ascend950_quant_allgather
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
set -euo pipefail          # 严格模式（推荐在调试完成后再打开）
IFS=$'\n\t' # 防止 read 受空格干扰

# ---------- 1️⃣ 把 CSV 转成 Unix 换行 ----------
if command -v dos2unix > /dev/null; then
    dos2unix -q "$CSV_FILE"
fi

# ---------- 2️⃣ 使用 process substitution 读取 ----------
CASE_IDX=0
BASE_PORT=$((20000 + ($$ % 10000)))

# 这里只能单次测试一个shape 如果循环测试多个shape会有问题
while IFS=',' read -r M K N; do
    N=${N//$'\r'/}
    echo "Processing test case: M=${M}, K=${K}, N=${N}"

    # --------- 生成 golden data ----------
    rm -f ./out/*_output.bin 2>/dev/null
    python3 "${UTILS_PATH}/gen_quant_allgather_hif8_data.py" \
        --rankSize "${RANK_SIZE}" -m "${M}" -n "${N}" -k "${K}" \
        --data_dir "${DATA_DIR}"

    # --------- 启动 MPI 进程 ----------
    # Set necessary parameters
    IPPORT="tcp://127.0.0.1:$((BASE_PORT + CASE_IDX * 10))"
    echo "Using SHMEM IPPORT: ${IPPORT}"

    # Start Process
    rank_pids=()
    for (( idx = 0; idx < ${RANK_SIZE}; idx = idx + 1 )); do
        ${EXEC_BIN} "$RANK_SIZE" "$idx" "$IPPORT" "$M" "$N" "$K" "${DATA_DIR}" "$1" &
        rank_pids+=("$!")
    done
    wait_for_ranks "${rank_pids[@]}" || exit $?

    sleep 1

    # --------- 验证每个 rank 的输出 ----------
    echo "Verifying results..."
    verify_pids=()
    for (( idx =0; idx < ${RANK_SIZE}; idx = idx + 1 )); do
        (
            if ! verify_log=$(python3 ${UTILS_PATH}/verify_result.py ./out/rank_${idx}_output.bin ./out/rank_${idx}_golden.bin hif8 ${M} ${N} ${K} 2>&1); then
                echo "$verify_log"
                exit 1
            fi
            echo "$verify_log"
            grep -q "PASS" <<< "$verify_log"
        ) &
        verify_pids+=("$!")
    done
    wait_for_ranks "${verify_pids[@]}" || exit $?

    CASE_IDX=$((CASE_IDX + 1))

done < <(tail -n +2 "$CSV_FILE")

echo "All test cases passed successfully!"

cd ${CURRENT_DIR}
