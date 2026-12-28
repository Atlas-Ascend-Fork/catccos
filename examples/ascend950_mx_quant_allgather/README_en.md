# Ascend 950 MX Quant + AllGather

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank dynamically computes an MX scale for every 32 values along N and quantizes its local BF16 matrix to FP8 or FP4. All ranks concatenate the quantized data and scales by row in source rank order, keeping corresponding rows aligned.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | The quantization subcore writes both results to symmetric SHMEM buffers. The communication subcore uses MTE GET to fetch quantized data and scales separately. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `X` | Input | `[M, N]` | BF16 | Row-major storage with independent grouping in each row. |
| `Y` | Output | `[RankSize × M, N]` | MXFP8 / MXFP4 | M rows per source. FP4 packs two values per byte. |
| `MxScale` | Output | `[RankSize × M, N/32]` | FP8 E8M0 | One scale per group. |

## Constraints

- `M` and `N` must be positive integers, with `N` divisible by 64 (the number of MX scale groups `N / 32` must be even). The test file uses `M,K,N` columns. The sample sets the placeholder `K` to 1.
- The script supports up to 8 NPUs. All ranks must use the same quantization format. The `dtype` argument selects the executable.

## Supported quantization formats

| Format | ElementOutput type | PACK_RATIO | target_emax | Build macro |
|------|-------------------|------------|-------------|--------|
| MXFP8 E4M3 | `float8_e4m3_t` | 1 | 8 | `MX_QUANT_DTYPE=0` |
| MXFP8 E5M2 | `float8_e5m2_t` | 1 | 15 | `MX_QUANT_DTYPE=1` |
| MXFP4 E2M1 | `float4_e2m1x2_t` | 2 | 2 | `MX_QUANT_DTYPE=2` |
| MXFP4 E1M2 | `float4_e1m2x2_t` | 2 | 0 | `MX_QUANT_DTYPE=3` |

## Build, run and verify

Follow the [repository README](../../README_en.md) to load CANN and set up Python. Starting at the repository root, enter the sample directory, build all formats and run the two-NPU test. The build script clears `build/` in the repository root. Save any artifacts you need first.

```bash
cd examples/ascend950_mx_quant_allgather
bash scripts/build.sh
bash scripts/run.sh 0,1
```

### Use an existing CMake build directory

Run these commands from the repository root after configuring CMake for Ascend 950. This command builds all targets.

```bash
cmake --build build
```

Use the corresponding target to build a single format.

```bash
cmake --build build --target ascend950_mx_quant_allgather              # fp8_e4m3 (default)
cmake --build build --target ascend950_mx_quant_allgather_e5m2         # fp8_e5m2
cmake --build build --target ascend950_mx_quant_allgather_fp4_e2m1     # fp4_e2m1
cmake --build build --target ascend950_mx_quant_allgather_fp4_e1m2     # fp4_e1m2
```

The executables are in `build/bin/`.

### Test each quantization format

Run these commands from the sample directory with comma-separated device IDs.

```bash
# Usage: bash scripts/run.sh <device_id_list> [dtype]

# Test fp8_e4m3 (default)
bash scripts/run.sh 0,1

# Test fp8_e5m2
bash scripts/run.sh 0,1 fp8_e5m2

# Test fp4_e2m1
bash scripts/run.sh 0,1 fp4_e2m1

# Test fp4_e1m2
bash scripts/run.sh 0,1 fp4_e1m2
```

The script compares quantized data and scales byte for byte on each rank. Expect `quant: PASS` and `mxscale: PASS` for every rank, followed by `All test cases passed successfully!`.

### Run manually

Run these commands from the repository root to check the quantized data on rank 0 only. Use `run.sh` to verify both outputs on every rank.

```bash
source 3rdparty/shmem/install/set_env.sh

# 1. Generate reference data
python3 examples/utils/gen_mx_quant_allgather_data.py \
    --rankSize 2 -m 512 -n 512 -k 1 \
    --block_size 32 --dtype fp8_e4m3 --data_dir ./out

# 2. Launch one process per rank (two NPUs)
EXEC_BIN=build/bin/ascend950_mx_quant_allgather
IPPORT="tcp://127.0.0.1:8789"
${EXEC_BIN} 2 0 ${IPPORT} 512 512 1 ./out 0,1 &
${EXEC_BIN} 2 1 ${IPPORT} 512 512 1 ./out 0,1 &
wait

# 3. Verify the results
python3 -c "
import numpy as np
a = np.fromfile('./out/rank_0_output.bin', dtype=np.uint8)
b = np.fromfile('./out/rank_0_golden.bin', dtype=np.uint8)
if a.size != 2 * m * n or a.size != b.size:
    raise SystemExit('quant: FAIL (size mismatch)')
diff = np.where(a != b)[0]
print(f'quant: {\"PASS\" if len(diff)==0 else \"FAIL\"} ({len(a)-len(diff)}/{len(a)} matched)')
"
```

### Configure test cases

Define test shapes in [scripts/test_shapes.csv](scripts/test_shapes.csv) using the following format.

```text
M,K,N
8192,1,1024
8190,1,1024
```

## Architecture

```text
┌──────────────────────────────────────────────────────────┐
│  Kernel: MxQuantAllGather                                │
│                                                          │
│  Subcore 1 (Quant)          Subcore 0 (Comm)             │
│  ┌──────────────────┐       ┌──────────────────────┐     │
│  │ CommBlockMxQuant  │──────▶│ BlockAllGather       │     │
│  │ bf16 → fp8/fp4   │ IPC   │ (quant data copy)    │     │
│  │ + MxScale (E8M0) │ sync  │                      │     │
│  │                  │──────▶│ BlockScaleGather     │     │
│  │                  │       │ (scale data copy)    │     │
│  └──────────────────┘       └──────────────────────┘     │
│                                                          │
│  Sync: aclshmem_fence() + aclshmemx_signal_op()          │
│  Backpressure: aclshmem_signal_wait_until()              │
└──────────────────────────────────────────────────────────┘
```

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`mx_quant_allgather.hpp` template](../../docs/en/api/comm/kernel/mx_quant_allgather.md)
