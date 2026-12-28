# AllGather + MatMul (HCCL backend)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A in source rank order and multiplies the result by its local B. The slice `C[i × M : (i + 1) × M, :]` holds `Aᵢ × B` for source rank `i`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A3 series products | The host calls `HcclCommInitAll` to create a communicator with one thread per NPU. `Arch::HcclComm<16>` provides HCCL windows and synchronization interfaces. The AIV uses MTE PUT to write blocks of A to remote windows. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `C` | Output | `[RankSize × M, N]` | FP16 | Each source occupies M consecutive rows. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 16 ranks on a single host.
- Both the [build configuration](CMakeLists.txt) and the [host registration](op_host/all_gather_matmul_hccl.cpp) specify `ascend910_93`. Use versions of CANN, HCCL and `msopgen` that support this model.
- Use the standalone build script in this directory. It recreates the local `build/` directory, generates a custom operator package and installs it in `build/custom_opp/`. The run script loads the environment from that directory automatically.

## Build, run and verify

Follow the [repository README](../../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_optional_backend/allgather_matmul_hccl
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

[gen_data.py](../../utils/gen_data.py) generates identical A and B matrices for all ranks. All ranks write to the same output file. The script runs [verify_result.py](../../utils/verify_result.py) to compare `out/output.bin` with `out/golden.bin`. Each check should report `PASS`.

## Related documentation

[`allgather_matmul_with_local_optional_backend.hpp` template](../../../docs/en/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) · [Operator overview](../../../docs/en/operators.md)
