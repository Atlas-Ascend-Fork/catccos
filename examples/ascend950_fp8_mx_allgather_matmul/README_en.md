# Ascend 950 MXFP8 AllGather + MatMul

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A from all sources and multiplies the result by its local weights B. Destination rank `j` stores the results in ascending source rank order. Block `i` satisfies `C_j[i*M:(i+1)*M, :] = A_i @ B_j`. Here A and B denote the matrices dequantized with their respective scales.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each rank uses MTE PUT to send A and its `aScale` separately. B and `bScale` stay local. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | MXFP8 E4M3 | Row block contributed by this rank. |
| `B` | Input | `[K, N]` | MXFP8 E4M3 | Local weights in row-major order. |
| `aScale` | Input | `[M, K/32]` | FP8 E8M0 | Each group of 32 values along K in a row of A shares one scale. |
| `bScale` | Input | `[K/32, N]` | FP8 E8M0 | Each group of 32 values along K in a column of B shares one scale. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Block i holds M rows of results for source i. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Use a multiple of 64 for `K` to match the data generator. Adjacent groups store their scales in pairs. The storage shapes of `aScale` and `bScale` are `[M, K/64, 2]` and `[K/64, N, 2]`, respectively.
- The current setting `commNpuSplit=2` requires at least two NPUs.
- When increasing K or the rank count, use `CheckCocTilingParams` on the host to check the symmetric memory required by each round of input blocks.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

The build script clears `build/` in the repository root. Save any artifacts you need before running it.

```bash
cd examples/ascend950_fp8_mx_allgather_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`mx_allgather_matmul.hpp` template](../../docs/en/api/dgemm/kernel/mx_allgather_matmul.md)
