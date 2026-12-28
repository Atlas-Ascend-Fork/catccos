# AllToAllV + GMM v2

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank provides M token rows grouped by destination expert. The ranks exchange row blocks according to the count table, regroup the received rows by local expert and multiply each group by its expert's weights.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | Each rank uses MTE GET to fetch the input blocks for its local experts from each source rank's SHMEM. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. `T` counts all rows routed to this rank's experts from all sources. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Input grouped by destination expert. |
| `B` | Input | `[L, K, N]` | FP16 | One row-major weight matrix per local expert. |
| `tokensPerExpert` | Input | `[RankSize, E]` | INT32 | Entry `i`, `j` counts the tokens that source rank i assigns to expert j. |
| `C` | Output | `[T, N]` | FP16 | Valid local output rows grouped by expert. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- The AIV count must be at least RankSize. Symmetric memory must exceed the combined size in bytes of all ranks' A matrices.
- `E` must be a positive multiple of `RankSize`. Counts must be nonnegative integers and sum to M across all experts for each source.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/alltoallv_gmm_v2
bash scripts/build.sh
bash scripts/run.sh 0,1 4
```

Run `bash scripts/run.sh <device_list> [expert_num]` with a comma-separated list of device IDs in `device_list`. The device count determines the expert parallelism degree. `expert_num` defaults to 4.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script compares `output/output_<rank>.bin` with `output/golden_<rank>.bin` on each rank. Each file stores `RankSize × M` rows, of which the first T are valid and the rest are zero-filled. Each check should report `PASS`.

## Related documentation

[`alltoallv_gmm_v2.hpp` template](../../docs/en/api/dgemm/kernel/alltoallv_gmm_v2.md) · [Operator overview](../../docs/en/operators.md)
