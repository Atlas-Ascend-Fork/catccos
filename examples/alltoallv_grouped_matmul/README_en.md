# AllToAllV + GroupedMatMul

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank provides M token rows grouped by destination expert. The ranks exchange row blocks according to the count table, regroup the received rows by local expert and multiply each group by its expert's weights.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | Each rank uses MTE PUT to write each expert's input blocks to the destination's SHMEM. The destination processes them in local expert order, then source rank order. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. `T` counts all rows routed to this rank's experts from all sources. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Input grouped by destination expert. |
| `B` | Input | `[L, K, N]` | FP16 | One row-major weight matrix per local expert. |
| `localTokensPerExpert` | Input | `[E]` | INT32 | Rows this rank assigns to each global expert. |
| `globalTokensPerLocalExpert` | Input | `[RankSize, L]` | INT32 | Rows each source assigns to each local expert. |
| `C` | Output | `[T, N]` | FP16 | Valid local output rows grouped by expert. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `E` must be a positive multiple of `RankSize`. Counts must be nonnegative integers and sum to M across all experts for each source.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/alltoallv_grouped_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

Run `bash scripts/run.sh <device_list> [ep_size] [expert_num]` with a comma-separated list of device IDs in `device_list`. `ep_size` defaults to 2 and must match the device count. `expert_num` defaults to 4. The example uses 8 experts.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

When running on 4 or 8 NPUs, pass the matching `ep_size` explicitly, for example `bash scripts/run.sh 0,1,2,3 4 8`.

### Verify the results

The script compares `output/output_<rank>.bin` with `output/golden_<rank>.bin` on each rank. Each file stores `RankSize × M` rows, of which the first T are valid and the rest are zero-filled. Each check should report `PASS`.

## Related documentation

[`alltoallv_grouped_matmul.hpp` template](../../docs/en/api/dgemm/kernel/alltoallv_grouped_matmul.md) · [Operator overview](../../docs/en/operators.md)
