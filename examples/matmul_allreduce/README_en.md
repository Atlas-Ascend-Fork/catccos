# MatMul + AllReduce

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank computes its local matrix product. The ranks sum corresponding elements, giving every rank the full `D = Σᵢ (Aᵢ × Bᵢ)`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIC computes matrix products in tiles. The AIV uses MTE GET to read partial results from SHMEM on the other ranks, accumulates them and writes the local output. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `D` | Output | `[M, N]` | FP16 | Identical sum on all ranks. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- All ranks must be able to access one another through SHMEM. The host checks symmetric memory capacity per round based on the AIC count, communication interval and rank count.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/matmul_allreduce
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

Rank 0 writes the full result to `out/output.bin`. The script uses [verify_result.py](../utils/verify_result.py) to compare it with the FP32 reference in `out/golden.bin`. Each check should report `PASS`.

## Related documentation

[`matmul_allreduce.hpp` template](../../docs/en/api/dgemm/kernel/matmul_allreduce.md) · [Operator overview](../../docs/en/operators.md)
