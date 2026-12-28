# GroupedMatMul + AllToAllV (TLA)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank performs grouped matrix multiplication using local expert weights and returns the results to the source ranks according to the token count table. Each source receives M rows in global expert order.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE GET to fetch this rank's result blocks from SHMEM on the ranks hosting the experts. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Input grouped by local expert and source rank. |
| `B` | Input | `[L, K, N]` | FP16 | One row-major weight matrix per local expert. |
| `localTokensPerExpert` | Input | `[E]` | INT32 | Rows this rank assigns to each global expert. |
| `globalTokensPerLocalExpert` | Input | `[RankSize, L]` | INT32 | Rows each source assigns to each local expert. |
| `C` | Output | `[M, N]` | FP16 | Valid results returned to this rank. |

The expert-side input `A` and returned result `C` are both described with `M` rows because the sample data generator uses balanced routing. With non-uniform routing, the expert input row count is the total received by local experts, while the returned result row count is the total originally sent by this rank.

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `E` must be a positive multiple of `RankSize`. Counts must be nonnegative integers and sum to M across all experts for each source.
- The generator assigns `M / RankSize` rows to each destination, so M must be divisible by `RankSize`. The host also requires `AIC count × 10` to be divisible by `RankSize`.
- The default `remote_atomic` strategy updates progress on the destination using remote atomic additions. If the PCIe link lacks remote atomic addition support, switch to `local_atomic` so each rank updates its own counters and peers read them remotely. All ranks must use the same strategy.

The second default case in `scripts/test_shapes.csv` uses `M = 3124`, which is not divisible by 8. Change that row to an `M` divisible by 8 before an 8-NPU run.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/grouped_matmul_alltoallv_tla
bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

Run `bash scripts/run.sh <device_list> [ep_size] [expert_num]` with a comma-separated list of device IDs in `device_list`. `ep_size` defaults to 2 and must match the device count. `expert_num` defaults to 8. The example uses 8 experts.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script compares `output/output_<rank>.bin` with `output/golden_<rank>.bin` for each rank. Each file stores `RankSize × M` rows. The first M are valid and the rest are zero-filled. Each check should report `PASS`.

### Optional local progress updates

Rebuild in the sample directory before running.

```bash
CATCCOS_ALLTOALLV_REMOTE_ATOMIC=OFF bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

## Related documentation

[`grouped_matmul_alltoallv_tla.hpp` template](../../docs/en/api/dgemm/kernel/grouped_matmul_alltoallv_tla.md) · [Operator overview](../../docs/en/operators.md)
