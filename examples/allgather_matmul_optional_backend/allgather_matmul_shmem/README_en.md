# AllGather + MatMul (SHMEM backend)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A in source rank order and multiplies the result by its local B. The slice `C[i × M : (i + 1) × M, :]` holds `Aᵢ × B` for source rank `i`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | `Arch::ShmemComm` provides symmetric memory and synchronization interfaces. The AIV uses MTE PUT to write row blocks of A to the SHMEM receive buffers on other NPUs. The AIC can read the local A directly and process remote blocks as they become available. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Each source occupies M consecutive rows. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Store B in row-major order. If `N` is not a multiple of 256 or `N ≥ 65536`, the host selects a template that pads B. Supply the input file in its original shape.
- This directory builds only the standalone `allgather_matmul_shmem` executable. The PyTorch extension and `run_all_examples.sh` do not include this variant.
- When increasing K or the rank count, use `CheckCocTilingParams` on the host to check that the symmetric memory can hold two rounds of received data padded along K.

## Build, run and verify

Follow the [repository README](../../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_optional_backend/allgather_matmul_shmem
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

[gen_data.py](../../utils/gen_data.py) generates identical A and B matrices for all ranks. All ranks write to the same output file. The script runs [verify_result.py](../../utils/verify_result.py) to compare `out/output.bin` with `out/golden.bin`. Each check should report `PASS`.

## Related documentation

[`allgather_matmul_with_local_optional_backend.hpp` template](../../../docs/en/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) · [Operator overview](../../../docs/en/operators.md)
