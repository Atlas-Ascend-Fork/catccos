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
transA=0
transB=0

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

cd ${PROJECT_ROOT}/examples/ascend950_mxfp8_matmul_alltoall/

DATA_DIR=`realpath ./out`
echo "DATA_DIR: $DATA_DIR"
EXEC_BIN=${PROJECT_ROOT}/build/bin/ascend950_mxfp8_matmul_alltoall

# out_dtype: 1 = FP16 (matches utils.DataType.FLOAT16)
OUT_DTYPE=1

verify_status=0
while IFS=',' read -r M K N; do
    echo "Processing test case: M=${M}, K=${K}, N=${N}"

    # Validate M is divisible by RANK_SIZE
    if [ $((M % RANK_SIZE)) -ne 0 ]; then
        echo "[ERROR] M=${M} must be divisible by RANK_SIZE=${RANK_SIZE}"
        continue
    fi

    # Validate N is divisible by RANK_SIZE (AllToAll along N)
    if [ $((N % RANK_SIZE)) -ne 0 ]; then
        echo "[ERROR] N=${N} must be divisible by RANK_SIZE=${RANK_SIZE}"
        continue
    fi

    # Generate golden data
    rm -rf ./out/*.bin
    python3 ${SCRIPT_DIR}/gen_data_slice_n.py ${OUT_DTYPE} ${RANK_SIZE} ${M} ${N} ${K} ${transA} ${transB} ${DATA_DIR}

    # Set necessary parameters
    IPPORT="tcp://127.0.0.1:8788"

    # Start Process
    rank_pids=()
    for (( idx = 0; idx < ${RANK_SIZE}; idx = idx + 1 )); do
        ${EXEC_BIN} "$RANK_SIZE" "$idx" "$IPPORT" "$M" "$N" "$K" "${DATA_DIR}" "$1" &
        rank_pids+=("$!")
    done
    wait_for_ranks "${rank_pids[@]}" || {
        verify_status=$?
        continue
    }

    # Verify output per rank
    for (( idx = 0; idx < ${RANK_SIZE}; idx = idx + 1 )); do
        echo "========== Verify rank ${idx} =========="
        python3 ${UTILS_PATH}/verify_result.py ${DATA_DIR}/output_${idx}.bin ${DATA_DIR}/golden_${idx}.bin ${OUT_DTYPE} ${M} ${N} ${K} || verify_status=1
    done
done < <(tail -n +2 "$CSV_FILE")

cd "${CURRENT_DIR}" || exit 1
exit "$verify_status"
