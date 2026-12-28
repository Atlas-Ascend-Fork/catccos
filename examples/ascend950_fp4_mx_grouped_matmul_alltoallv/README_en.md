# Ascend 950 MXFP4 GroupedMatMul + AllToAllV

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank groups inputs by local expert and computes `C_e = A_e @ B_e` for each expert using MX scales grouped along K. It splits each result into variable-length row blocks by destination rank. After AllToAllV exchanges the blocks, each destination concatenates them in global expert order.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each receiver uses the count table and MTE GET to fetch its output blocks from symmetric memory on each expert's rank. |

## Sample parameters

`RankSize` is the number of NPUs, `E` is the global expert count and `P` is the expert parallelism degree (`ep_size`). Each rank hosts `L = E/P` experts. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | MXFP4 E2M1 | Grouped by local expert and then ordered by destination rank. |
| `B` | Input | `[L, K, N]` | MXFP4 E2M1 | One K × N weight matrix per local expert. |
| `aScale` | Input | `[M, K/32]` | FP8 E8M0 | Each group of 32 values along K in a row of A shares one scale. |
| `bScale` | Input | `[L, K/32, N]` | FP8 E8M0 | Each group of 32 values along K in a column of B shares one scale. |
| `localTokensPerExpert` | Input | `[E]` | INT32 | Rows this rank receives from each global expert. |
| `globalTokensPerLocalExpert` | Input | `[RankSize, L]` | INT32 | Rows each local expert sends to each destination. The first dimension indexes destination ranks. |
| `D` | Output | `[T, N]` | FP16 | Capacity for RankSize × M rows. The number of valid rows equals the sum of this rank's receive counts. |

`A`, `B` and the output matrix use contiguous `RowMajor` storage. The Shape column describes the logical valid output, while device buffers and files are allocated for up to `RankSize × M` rows.

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Set `ep_size` to the number of NPUs in this sample. `expert_num` must be a positive multiple of `ep_size`. Both count tables must describe the same token routing.
- The generator assigns `M/RankSize` rows per destination, so `M` must be divisible by `RankSize`. When `P = RankSize`, the first M output rows on each rank are valid.
- The host checks that `AIC count × commInterval` is divisible by `RankSize`. This sample sets `commInterval` to 10.
- Use a multiple of 64 for `K` to match the data generator. Adjacent groups store their scales in pairs. The storage shapes of `aScale` and `bScale` are `[M, K/64, 2]` and `[L, K/64, N, 2]`, respectively.
- FP4 packs two values per byte. For row-wise packing, `N` must also be even.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/ascend950_fp4_mx_grouped_matmul_alltoallv
bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

Run `bash scripts/run.sh device_list [ep_size] [expert_num]`. `ep_size` defaults to 2 and `expert_num` to 8. Pass comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

When running on 4 or 8 NPUs, pass the matching `ep_size` explicitly, for example `bash scripts/run.sh 0,1,2,3 4 8`.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`grouped_matmul_alltoallv_mx.hpp` template](../../docs/en/api/dgemm/kernel/grouped_matmul_alltoallv_mx.md)
