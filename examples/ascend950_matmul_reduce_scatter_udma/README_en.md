# Ascend 950 MatMul + ReduceScatter (UDMA)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank computes its local product `C_i = A_i @ B_i`. The ranks sum corresponding elements and split the result evenly along M. With `h = M/RankSize`, rank `j` keeps `D_j = sum_i C_i[j*h:(j+1)*h, :]`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Transfers use UDMA GET across ranks and MTE locally. Each rank fetches remote row blocks into a staging buffer, waits for UDMA completion and reduces the blocks into D using local MTE copies and atomic additions. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `D` | Output | `[M/RankSize, N]` | FP16 | Contiguous row block assigned to this rank after reduction. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `M` must be divisible by `RankSize` to give every rank the same number of rows.
- The host checks that `AIC count × commInterval` is divisible by `RankSize`. This sample sets `commInterval` to 10.
- SHMEM must support UDMA. The total staging space across all communication stages must fit within `SHMEM_BUFF_BYTES`.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/ascend950_matmul_reduce_scatter_udma
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). The ranks write their row blocks to a shared `output.bin` in rank order. The script compares the full concatenated matrix with `golden.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`matmul_reduce_scatter_udma_tla.hpp` template](../../docs/en/api/dgemm/kernel/matmul_reduce_scatter_udma_tla.md)
