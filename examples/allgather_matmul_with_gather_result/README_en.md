# AllGather + MatMul (retain the gathered matrix)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A in source rank order and multiplies the result by its local B. The slice `C[i × M : (i + 1) × M, :]` holds `Aᵢ × B` for source rank `i`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE PUT to write row blocks of A to each NPU and retains the complete gathered matrix. The AIC computes C from the gathered blocks and its local B. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `gatherA` | Output | `[RankSize × M, K]` | FP16 | A concatenated by row in the same source order as C. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Each source occupies M consecutive rows. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- In addition to C, allocate `2 × RankSize × M × K` bytes for `gatherA` on each NPU.
- When increasing K or the rank count, use `CheckCocTilingParams` on the host to check that the symmetric memory can hold two rounds of received data padded along K.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_with_gather_result
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

[gen_data.py](../utils/gen_data.py) generates identical A and B matrices for all ranks. All ranks write to the same output file. The script runs [verify_result.py](../utils/verify_result.py) to compare `out/output.bin` with `out/golden.bin`. It also compares `output_gather_a.bin` with `gather_a.bin`. Both checks must report `PASS`.

## Related documentation

[`allgather_matmul_with_gather_result.hpp` template](../../docs/en/api/dgemm/kernel/allgather_matmul_with_gather_result.md) · [Operator overview](../../docs/en/operators.md)
