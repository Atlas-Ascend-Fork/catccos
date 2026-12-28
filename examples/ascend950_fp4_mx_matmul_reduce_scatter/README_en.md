# Ascend 950 MXFP4 MatMul + ReduceScatter

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank computes its local product `C_i = A_i @ B_i` using scales for A and B grouped along K. The ranks sum corresponding elements and split the result evenly along M. With `h = M/RankSize`, rank `j` keeps `D_j = sum_i C_i[j*h:(j+1)*h, :]`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each rank uses MTE GET to read its row blocks from symmetric memory on other NPUs and accumulates the results locally. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | MXFP4 E2M1 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | MXFP4 E2M1 | Local right matrix in row-major order. |
| `aScale` | Input | `[M, K/32]` | FP8 E8M0 | Each group of 32 values along K in a row of A shares one scale. |
| `bScale` | Input | `[K/32, N]` | FP8 E8M0 | Each group of 32 values along K in a column of B shares one scale. |
| `D` | Output | `[M/RankSize, N]` | FP16 | Contiguous row block assigned to this rank after reduction. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `M` must be divisible by `RankSize` to give every rank the same number of rows.
- The host checks that `AIC count × commInterval` is divisible by `RankSize`. This sample sets `commInterval` to 10.
- Use a multiple of 64 for `K` to match the data generator. Adjacent groups store their scales in pairs. The storage shapes of `aScale` and `bScale` are `[M, K/64, 2]` and `[K/64, N, 2]`, respectively.
- FP4 packs two values per byte. For row-wise packing, `N` must also be even.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/ascend950_fp4_mx_matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). The ranks write their row blocks to a shared `output.bin` in rank order. The script compares the full concatenated matrix with `golden.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`matmul_reduce_scatter_mx_tla.hpp` template](../../docs/en/api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md)
