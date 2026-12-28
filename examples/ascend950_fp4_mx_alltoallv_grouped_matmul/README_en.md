# Ascend 950 MXFP4 AllToAllV + GroupedMatMul

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank partitions its input rows by global expert ID and sends each segment to the rank hosting that expert. The receiver concatenates rows by local expert and then source rank. Each expert e computes `C_e = A_e @ B_e` using MX scales grouped along K. The number of rows an expert receives can vary by source.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each rank uses the count table and MTE PUT to write contiguous row blocks of A to the destination's symmetric memory. `aScale` travels with its corresponding A while `bScale` stays on the expert's rank. |

## Sample parameters

`RankSize` is the number of NPUs, `E` is the global expert count and `P` is the expert parallelism degree (`ep_size`). Each rank hosts `L = E/P` experts. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | MXFP4 E2M1 | M tokens in global expert order. |
| `B` | Input | `[L, K, N]` | MXFP4 E2M1 | One K × N weight matrix per local expert. |
| `aScale` | Input | `[M, K/32]` | FP8 E8M0 | Each group of 32 values along K in a row of A shares one scale. |
| `bScale` | Input | `[L, K/32, N]` | FP8 E8M0 | Each group of 32 values along K in a column of B shares one scale. |
| `localTokensPerExpert` | Input | `[E]` | INT32 | Rows this rank sends to each global expert, totaling M. |
| `globalTokensPerLocalExpert` | Input | `[RankSize, L]` | INT32 | Rows each source sends to each local expert, totaling T. |
| `C` | Output | `[T, N]` | FP16 | Capacity for RankSize × M rows. The first T rows are valid and sorted by local expert ID. |

`A`, `B` and the output matrix use contiguous `RowMajor` storage. The Shape column describes the logical valid output, while device buffers and files are allocated for up to `RankSize × M` rows.

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Set `ep_size` to the number of NPUs in this sample. `expert_num` must be a positive multiple of `ep_size`. Both count tables must describe the same token routing.
- T depends on routing. The MatMul row count for each expert is the sum of its column in `globalTokensPerLocalExpert`.
- Use a multiple of 64 for `K` to match the data generator. Adjacent groups store their scales in pairs. The storage shapes of `aScale` and `bScale` are `[M, K/64, 2]` and `[L, K/64, N, 2]`, respectively.
- FP4 packs two values per byte. For row-wise packing, `N` must also be even.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

The build script clears `build/` in the repository root. Save any artifacts you need before running it.

```bash
cd examples/ascend950_fp4_mx_alltoallv_grouped_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list [ep_size] [expert_num]`. `ep_size` defaults to 2 and `expert_num` to 4. Pass comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

When running on 4 or 8 NPUs, pass the matching `ep_size` explicitly, for example `bash scripts/run.sh 0,1,2,3 4 8`.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`mx_alltoallv_group_matmul.hpp` template](../../docs/en/api/dgemm/kernel/mx_alltoallv_group_matmul.md)
