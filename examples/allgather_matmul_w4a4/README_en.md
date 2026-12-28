# AllGather + MatMul (W4A4)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank gathers rows of INT4 A and multiplies them by its local INT4 weights B. Per-column scaling produces an FP16 intermediate. Multiplying by the per-token scales gives the BF16 output.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE GET to read packed INT4 data from remote symmetric memory and concatenates row blocks in source rank order. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | INT4 | Row-major, with two adjacent values packed into each byte. |
| `B` | Input | `[K, N]` | INT4 | Local weights reordered into the `zN` layout. |
| `scale` | Input | `[N]` | UINT64 | Encoded per-column scales. |
| `perTokenScale` | Input | `[RankSize × M]` | FP32 | One scale per gathered token. |
| `D` | Output | `[RankSize × M, N]` | BF16 | Final results in source rank order. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- The script fixes `transA = transB = 0`. The [data generator](../utils/gen_allgather_matmul_w4a4_data.py) requires K to be a multiple of 16 and N a multiple of 64.
- INT4 ranges from `[-8, 7]` with even-indexed elements in the low four bits. The table shows logical shapes. A and B occupy `M × K / 2` and `K × N / 2` bytes, respectively.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_w4a4
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script compares `output_rank<rank>.bin` with `golden_rank<rank>.bin` in `out/` for each rank using BF16 (type ID 27). Each check should report `PASS`.

## Related documentation

[`allgather_matmul_w4a4.hpp` template](../../docs/en/api/dgemm/kernel/allgather_matmul_w4a4.md) · [Operator overview](../../docs/en/operators.md)
