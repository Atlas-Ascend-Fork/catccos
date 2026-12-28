# Ascend 950 AllGather + MatMul

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A from all sources and multiplies the result by its local weights B. Destination rank `j` stores the results in ascending source rank order. Block `i` satisfies `C_j[i*M:(i+1)*M, :] = A_i @ B_j`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each rank uses MTE PUT to write blocks of its local A to symmetric SHMEM buffers on every NPU. The matrix cores read and process one block at a time. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Row block contributed by this rank. |
| `B` | Input | `[K, N]` | FP16 | Local weights in row-major order. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Block i holds M rows of results for source i. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- The default check reads the output of rank 1, so use at least two NPUs.
- When increasing K or the rank count, use `CheckCocTilingParams` on the host to check the symmetric memory required by each round of input blocks.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/ascend950_allgather_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). All ranks use identical A and B matrices. Only rank 1 writes `output.bin`. The check covers the full result on rank 1 and should report `PASS` for every case.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_allgather_matmul.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_allgather_matmul.md)
