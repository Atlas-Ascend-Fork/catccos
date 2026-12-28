# Ascend 950 MatMul + AllToAll

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank computes `C_i = A_i @ B` and splits C evenly along M into RankSize blocks. With `h = M/RankSize`, rank `j` takes block j from each source i, giving `D_j[i*h:(i+1)*h, :] = C_i[j*h:(j+1)*h, :]`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each destination uses MTE GET to fetch result blocks from each source's symmetric memory and concatenates them in source rank order. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | A distinct left matrix on each rank. |
| `B` | Input | `[K, N]` | FP16 | Local weights. All ranks use the same test data. |
| `D` | Output | `[M, N]` | FP16 | Each source contributes M/RankSize rows with all N columns. |

`A`, `B` and the output matrix use contiguous `RowMajor` storage.

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `M` must be divisible by `RankSize`. The script skips cases that cannot be split evenly.
- The host checks that `AIC count × commInterval` is divisible by `RankSize`. This sample sets `commInterval` to 10.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

The build script clears `build/` in the repository root. Save any artifacts you need before running it.

```bash
cd examples/ascend950_matmul_alltoall
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_matmul_alltoall.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_matmul_alltoall.md)
