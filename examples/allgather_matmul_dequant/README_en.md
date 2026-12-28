# AllGather + MatMul + Dequant

[简体中文](README.md)

[main.cpp](main.cpp)

## Overview

Each rank gathers INT8 matrices A in source rank order and multiplies the result by its local B. The matrix core accumulates in INT32. Fixpipe dequantizes each column and writes FP16 output.

`D = FP16((AllGather(A) × B) ⊙ scale)`, where `⊙` multiplies each column by its corresponding decoded `scale` value.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE PUT to write INT8 row blocks to symmetric SHMEM buffers on each NPU. Two buffers alternate between rounds. Each round gathers up to `128 × 3 = 384` rows per source. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | INT8 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | INT8 | Local right matrix in row-major order. |
| `scale` | Input | `[N]` | UINT64 | Encoded per-column scales for Fixpipe. |
| `D` | Output | `[RankSize × M, N]` | FP16 | Dequantized results in source rank order. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Use the generated `scale_gm.bin`, with one `uint64_t` per column. Each rank needs enough symmetric memory for two rounds of INT8 tiles padded along K.
- If `N` is not a multiple of 512 or `N ≥ 65536`, the host selects an implementation that pads B. Keep the B file in `[K, N]` shape.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_dequant
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script generates `a_gm_rank<rank>.bin` and `b_gm_rank<rank>.bin` for each rank in `out/` and compares each `output_rank<rank>.bin` with its corresponding `golden_rank<rank>.bin`. Each check should report `PASS`.

## Related documentation

[`allgather_matmul_dequant.hpp` template](../../docs/en/api/dgemm/kernel/allgather_matmul_dequant.md) · [Operator overview](../../docs/en/operators.md)
