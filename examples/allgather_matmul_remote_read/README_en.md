# AllGather + MatMul (remote read)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A in source rank order and multiplies the result by its local B. The slice `C[i × M : (i + 1) × M, :]` holds `Aᵢ × B` for source rank `i`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | Each rank makes A available to peers in SHMEM. The AIV fetches the required row blocks with MTE GET. The AIC reads and processes them from the local buffer. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Each source occupies M consecutive rows. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Symmetric memory must hold a staging copy of the local A and two rounds of received data. Round K up to a multiple of `Catlass::BYTE_PER_FRACTAL / sizeof(fp16_t)` elements.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_remote_read
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

[gen_data.py](../utils/gen_data.py) generates identical A and B matrices for all ranks. All ranks write to the same output file. The script runs [verify_result.py](../utils/verify_result.py) to compare `out/output.bin` with `out/golden.bin`. Each check should report `PASS`.

### Select the local compute path

The default setting `0` copies A from all sources to `gmSymmetric` before computation. At `1`, the AIC reads the local `gmA` directly and performs remote reads only for other ranks. Rebuild after changing this option.

```bash
# Equivalent to the default build
bash scripts/build.sh -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=0
# Read local data directly
bash scripts/build.sh -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=1
bash scripts/run.sh 0,1
```

`build.sh` passes the option to CMake, which forwards it to the [device configuration](allgather_matmul_remote_read_device.h) through `COMPILE_DEFINITIONS`. The log identifies the active variant with `[TEST] ALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT: 0` or `1`.

## Related documentation

[`allgather_matmul_with_remote_read.hpp` template](../../docs/en/api/dgemm/kernel/allgather_matmul_with_remote_read.md) · [`allgather_matmul_with_remote_read_local_mm_opt.hpp` template](../../docs/en/api/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.md) · [Operator overview](../../docs/en/operators.md)
