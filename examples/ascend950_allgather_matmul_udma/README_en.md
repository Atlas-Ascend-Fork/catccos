# Ascend 950 AllGather + MatMul (UDMA)

[简体中文](README.md)

[main.cpp](main.cpp)

## Overview

Each rank concatenates the rows of A from all sources and multiplies the result by its local weights B. Destination rank `j` stores the results in ascending source rank order. Block `i` satisfies `C_j[i*M:(i+1)*M, :] = A_i @ B_j`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Local transfers use MTE and inter-rank transfers use UDMA PUT. One subcore copies A to local symmetric memory. Another sends the blocks to peers and waits for the queue to complete. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Row block contributed by this rank. |
| `B` | Input | `[K, N]` | FP16 | Local weights in row-major order. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Block i holds M rows of results for source i. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Inter-rank transfers require a working SHMEM UDMA path.
- When increasing K or the rank count, use `CheckCocTilingParams` on the host to check the symmetric memory required by each round of input blocks.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

The build script clears `build/` in the repository root. Save any artifacts you need before running it.

```bash
cd examples/ascend950_allgather_matmul_udma
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_allgather_matmul_with_udma.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_allgather_matmul_with_udma.md)
