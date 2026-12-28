# GMM + AllToAllV v2

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank performs grouped matrix multiplication using local expert weights and returns the results to the source ranks according to the token count table. Each source receives M rows in global expert order.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE PUT to write each group's results to the source rank's SHMEM shard. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Input grouped by local expert and source rank. |
| `B` | Input | `[L, K, N]` | FP16 | One row-major weight matrix per local expert. |
| `tokensPerExpert` | Input | `[RankSize, E]` | INT32 | Entry `i`, `j` counts the tokens that source rank i assigns to expert j. |
| `C` | Output | `[M, N]` | FP16 | Valid results returned to this rank. |

The expert-side input `A` and returned result `C` are both described with `M` rows because the sample data generator uses balanced routing. With non-uniform routing, the expert input row count is the total received by local experts, while the returned result row count is the total originally sent by this rank.

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `E` must be a positive multiple of `RankSize`. Counts must be nonnegative integers and sum to M across all experts for each source.
- The generator assigns `M / RankSize` rows to each destination, so M must be divisible by `RankSize`. The host also requires `AIC count × 10` to be divisible by `RankSize`.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/gmm_alltoallv_v2
bash scripts/build.sh
source ../../3rdparty/shmem/install/set_env.sh
bash scripts/run.sh 0,1 2 8
```

Run `bash scripts/run.sh <device_list> [ep_size] [expert_num]` with a comma-separated list of device IDs in `device_list`. `ep_size` defaults to 2 and must match the device count. `expert_num` defaults to 8. The example uses 8 experts.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script compares `output/output_<rank>.bin` with `output/golden_<rank>.bin` for each rank. Each file stores `RankSize × M` rows. The first M are valid and the rest are zero-filled. Each check should report `PASS`.

## Related documentation

[`gmm_alltoallv_v2.hpp` template](../../docs/en/api/dgemm/kernel/gmm_alltoallv_v2.md) · [Operator overview](../../docs/en/operators.md)
