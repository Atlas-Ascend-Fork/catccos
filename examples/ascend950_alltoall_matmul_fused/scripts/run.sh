#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -eo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
fail() { echo "[ERROR] $*" >&2; exit 1; }

if [ "${1:-}" = -h ] || [ "${1:-}" = --help ]; then
    cat <<'EOF'
Usage: bash scripts/run.sh [device_id_list]
  DTYPE=mxfp8           mxfp8 or bf16; one complete fused invocation per iteration.
  M=10000 N=4096        Output shape is [M,N]; input A is [WORLD_SIZE*M,K/WORLD_SIZE].
  K=WORLD_SIZE*256      Full K after AllToAll for MXFP8.
                       BF16 defaults: M=3667 N=3328 K=12288.
  WINDOW_ROWS=512       Positive multiple of 256; compute tile M remains 256.
  RING_SLOTS=4          Configurable ring depth, at least 2.
  ITERATIONS=25         Complete fused calls, including warmup.
  WARMUP=5              Initial calls omitted from the timing summary.
  LOCAL_RANKS=16        Local device count, matching build-time GROUP_SIZE.
  NODE_COUNT=2          One or two nodes with equal device counts.
  WORLD_SIZE=<ranks>    Defaults to NODE_COUNT*LOCAL_RANKS.
  NODE_RANK=0           This node's index.
  START_DEVICE=0        First selected device; or pass an explicit device_id_list.
  IPPORT=tcp://<rank0-host>:12560  Same bootstrap endpoint on both nodes.
  DATA_PATH=<dir>       Input/output directory; omitted: generate inputs in LOG_DIR/data.
  CSV_FILE=<path>       Optional DTYPE,M,K,N or M,K,N case list.
  CHECK_RESULT=1        Compare every output element against the CPU reference.
  PYTHON_BIN=python3    Interpreter for input generation, validation and summaries.
  RUN_TIMEOUT=300       Per-rank timeout in seconds.
  LOG_DIR=<path>        Logs and timing summary.
EOF
    exit 0
fi
[ "$#" -le 1 ] || fail "expected at most one device list"
PYTHON_BIN=${PYTHON_BIN:-python3}
DTYPE=${DTYPE:-mxfp8}
SEED=${SEED:-1}
if [ "$#" -eq 1 ]; then
    DEVICE_LIST=$1
else
    LOCAL_RANKS=${LOCAL_RANKS:-16}
    START_DEVICE=${START_DEVICE:-0}
    DEVICE_LIST=$(seq -s, "$START_DEVICE" "$((START_DEVICE + LOCAL_RANKS - 1))")
fi
IFS=',' read -r -a DEVICE_IDS <<< "$DEVICE_LIST"
LOCAL_RANKS=${#DEVICE_IDS[@]}
RANK_SIZE=${WORLD_SIZE:-$((${NODE_COUNT:-2} * LOCAL_RANKS))}
(( RANK_SIZE % LOCAL_RANKS == 0 )) || fail "WORLD_SIZE must be divisible by the local device count"
NODE_COUNT=$((RANK_SIZE / LOCAL_RANKS))
NODE_RANK=${NODE_RANK:-0}
(( NODE_COUNT >= 1 && NODE_COUNT <= 2 && NODE_RANK < NODE_COUNT )) || fail "invalid node topology"
export LOCAL_RANKS NODE_COUNT NODE_RANK DTYPE

if [ -z "${M:-}" ] && [ -n "${CSV_FILE:-}" ]; then
    CASES=$("$PYTHON_BIN" - "$CSV_FILE" "$DTYPE" <<'PY'
import csv
import sys
with open(sys.argv[1], encoding='utf-8-sig', newline='') as source:
    for row in csv.DictReader(source):
        if row.get('DTYPE', sys.argv[2]) == sys.argv[2]:
            print(*(int(row[key]) for key in ('M', 'K', 'N')))
PY
    )
    CASE_LOG_ROOT=${LOG_DIR:-"$SCRIPT_DIR/../out/csv-$(date +%Y%m%d-%H%M%S)-node$NODE_RANK"}
    while read -r case_m case_k case_n; do
        WORLD_SIZE="$RANK_SIZE" M="$case_m" K="$case_k" N="$case_n" \
            LOG_DIR="$CASE_LOG_ROOT/m$case_m-k$case_k-n$case_n" bash "$SCRIPT_DIR/run.sh" "$DEVICE_LIST"
    done <<< "$CASES"
    exit 0
fi
if [ "$DTYPE" = bf16 ]; then
    M=${M:-3667}; K=${K:-12288}; N=${N:-3328}
else
    M=${M:-10000}; K=${K:-$((RANK_SIZE * 256))}; N=${N:-4096}
fi
ITERATIONS=${ITERATIONS:-25}
WARMUP=${WARMUP:-$((ITERATIONS > 5 ? 5 : 0))}
WINDOW_ROWS=${WINDOW_ROWS:-512}
RING_SLOTS=${RING_SLOTS:-4}
RUN_TIMEOUT=${RUN_TIMEOUT:-300}
CHECK_RESULT=${CHECK_RESULT:-1}
IPPORT=${IPPORT:-tcp://127.0.0.1:12560}
export ITERATIONS WINDOW_ROWS RING_SLOTS
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
source "${SHMEM_HOME_PATH:-$PROJECT_ROOT/3rdparty/shmem/install}/set_env.sh"
set -u
EXEC_BIN="$PROJECT_ROOT/build/bin/a2a_matmul"
[ -x "$EXEC_BIN" ] || fail "build a2a_matmul first"
cmp -s "$SHMEM_HOME_PATH/version.info" "$PROJECT_ROOT/build/bin/alltoall_matmul_fused_shmem_version.info" ||
    fail "SHMEM SDK changed; rebuild a2a_matmul"
LOG_DIR=${LOG_DIR:-"$SCRIPT_DIR/../out/m$M-node$NODE_RANK-$(date +%Y%m%d-%H%M%S)-$$"}
mkdir -p "$LOG_DIR"
LOG_DIR=$(cd "$LOG_DIR" && pwd)
DATA_PATH=${DATA_PATH:-}
RANK_START=$((NODE_RANK * LOCAL_RANKS))
DATA_ARGS=(--world "$RANK_SIZE" --m "$M" --k "$K" --n "$N" --dtype "$DTYPE" --seed "$SEED")
RANK_ARGS=(--rank-start "$RANK_START" --rank-count "$LOCAL_RANKS")
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
if [ -z "$DATA_PATH" ]; then
    DATA_PATH="$LOG_DIR/data"
    "$PYTHON_BIN" "$SCRIPT_DIR/gen_data.py" generate "$DATA_PATH" "${DATA_ARGS[@]}" "${RANK_ARGS[@]}" \
        > "$LOG_DIR/generate.log" 2>&1
fi
DATA_PATH=$(cd "$DATA_PATH" && pwd)
"$PYTHON_BIN" "$SCRIPT_DIR/gen_data.py" check-inputs "$DATA_PATH" "${DATA_ARGS[@]}" "${RANK_ARGS[@]}"
npu-smi info > "$LOG_DIR/preflight.txt"
for device in "${DEVICE_IDS[@]}"; do
    grep -Eq "No running processes found in NPU $device([[:space:]]|\\|)" "$LOG_DIR/preflight.txt" ||
        fail "selected NPU $device is busy or unavailable"
done
{
    printf 'world=%s\nnode_rank=%s\ndevices=%s\ndtype=%s\nM=%s\nN=%s\nK=%s\nwindow_rows=%s\nring_slots=%s\n' \
        "$RANK_SIZE" "$NODE_RANK" "$DEVICE_LIST" "$DTYPE" "$M" "$N" "$K" "$WINDOW_ROWS" "$RING_SLOTS"
    sha256sum "$EXEC_BIN" "$PROJECT_ROOT/build/bin/liba2a_matmul_impl.so"
} > "$LOG_DIR/manifest.txt"
PIDS=()
cleanup() {
    for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((local = 0; local < LOCAL_RANKS; ++local)); do
    rank=$((RANK_START + local))
    timeout --signal=TERM --kill-after=10s "${RUN_TIMEOUT}s" \
        "$EXEC_BIN" "$RANK_SIZE" "$rank" "$IPPORT" "$M" "$N" "$K" "$DATA_PATH" "$DEVICE_LIST" \
        > "$LOG_DIR/rank$rank.log" 2>&1 &
    PIDS+=("$!")
done
STATUS=0
for ((local = 0; local < LOCAL_RANKS; ++local)); do
    rc=0
    wait "${PIDS[$local]}" || rc=$?
    unset 'PIDS[local]'
    printf 'rank=%s exit=%s\n' "$((RANK_START + local))" "$rc" >> "$LOG_DIR/exits.txt"
    if [ "$rc" -ne 0 ]; then STATUS=1; fi
done
npu-smi info > "$LOG_DIR/postflight.txt"
[ "$STATUS" -eq 0 ] || fail "one or more ranks failed; see $LOG_DIR"
if [ "$CHECK_RESULT" = 1 ]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/gen_data.py" check "$DATA_PATH" "${DATA_ARGS[@]}" "${RANK_ARGS[@]}" \
        > "$LOG_DIR/correctness.log" 2>&1
fi
"$PYTHON_BIN" - "$LOG_DIR" "$RANK_START" "$LOCAL_RANKS" "$ITERATIONS" "$WARMUP" <<'PY'
import json
import math
from pathlib import Path
import statistics
import sys
directory = Path(sys.argv[1])
first, count, iterations, warmup = map(int, sys.argv[2:])
if not 0 <= warmup < iterations:
    raise SystemExit('WARMUP must be smaller than ITERATIONS')
samples = [dict() for _ in range(iterations)]
for rank in range(first, first + count):
    for line in (directory / f'rank{rank}.log').read_text().splitlines():
        if line.startswith('TIMING '):
            fields = dict(item.split('=', 1) for item in line.split()[1:])
            iteration, value = int(fields['iter']), float(fields['total_us'])
            if not 0 <= iteration < iterations or rank in samples[iteration] or not math.isfinite(value) or value < 0:
                raise SystemExit(f'invalid timing from rank {rank}')
            samples[iteration][rank] = value
if any(len(row) != count for row in samples):
    raise SystemExit('missing rank timings')
maxima = [max(row.values()) for row in samples[warmup:]]
result = dict(first_rank=first, local_ranks=count, warmup=warmup,
              mean_local_rank_max_us=statistics.mean(maxima), samples_us=maxima)
(directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
PY
echo "[PASS] Logs: $LOG_DIR"
