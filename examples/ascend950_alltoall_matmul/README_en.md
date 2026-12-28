# Ascend 950 AllToAll + MatMul

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank splits A evenly along M into RankSize blocks. The ranks exchange blocks and multiply the received rows by their local B. With `h = M/RankSize`, block `i` on rank `j` satisfies `C_j[i*h:(i+1)*h, :] = A_i[j*h:(j+1)*h, :] @ B_j`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Source i uses MTE PUT to write block j of A to symmetric memory on destination j. The receiver processes the blocks in source order. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | A distinct left matrix on each rank. |
| `B` | Input | `[K, N]` | FP16 | Local weights. All ranks use the same test data. |
| `C` | Output | `[M, N]` | FP16 | Each source contributes M/RankSize rows with all N columns. |

`A`, `B` and the output matrix use contiguous `RowMajor` storage.

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `M` must be divisible by `RankSize`. The script skips cases that cannot be split evenly.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/ascend950_alltoall_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_alltoall_matmul.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_alltoall_matmul.md)
