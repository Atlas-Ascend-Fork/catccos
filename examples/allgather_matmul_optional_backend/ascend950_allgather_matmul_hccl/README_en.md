# Ascend 950 AllGather + MatMul (HCCL)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A from all sources and multiplies the result by its local weights B. On destination rank `j`, row block `i` satisfies `C_j[i*M:(i+1)*M, :] = A_i @ B_j`. Each rank contributes up to `m0 × commInterval = 128 × 3 = 384` rows per round and sends only the remaining rows in the last round.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | HCCL AllGather on the CCU. `Arch::Ascend950HcommComm` calls the high-level HCCL API to write the result to a double-buffered local workspace. When communication finishes, it signals the matrix core to read the current buffer. This path requires no remote window access through `GetWindowsInAddr` or `GetRankDim`. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank. All matrices use row-major storage.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Row block contributed by this rank. |
| `B` | Input | `[K, N]` | FP16 | Local weights that stay on this rank. |
| `C` | Output | `[RankSize × M, N]` | FP16 | M rows per source in ascending source rank order. |

## Constraints

- Use 1 to 16 NPUs on a single host. `M`, `K` and `N` must be positive integers, with identical shapes on all ranks.
- The [host operator](op_host/all_gather_matmul_hccl.cpp) registers the MC2 service as `HcclServerType::CCU`. CANN must provide `msopgen` and the runtime must support `NnopbaseSetHcclServerType`. Compiling the shared headers still requires the SHMEM environment.
- Each rank's workspace includes a 16 MiB HCCL window and a gather buffer for `2 × RankSize × 384 × K` FP16 elements.

## Build, run and verify

Follow the [repository README](../../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl
bash scripts/build.sh
bash scripts/run.sh 0,1
```

The script sets `CATLASS_ARCH=3510`. If your toolkit requires a specific model, replace the build step with the following command in this sample directory. Replace the two defaults with the `msopgen` product name and CANN compute unit name, respectively.

```bash
ASCEND950_NPU_MODULE=Ascend950 \
ASCEND950_COMPUTE_UNIT=ascend950 \
bash scripts/build.sh
```

The build script recreates this sample's `build` directory and installs the custom operator package in `build/custom_opp`. The run script sources the package's `set_env.bash` automatically. Pass comma-separated NPU IDs to `bash scripts/run.sh device_list`. This example starts a single process with one thread each for devices 6 and 7.

### Verify the results

Specify `M,K,N` in [scripts/test_shapes.csv](scripts/test_shapes.csv). For each row, the script generates a common A and B for all ranks. After all threads finish, it runs [verify_result.py](../../utils/verify_result.py) to compare `out/output.bin` with `out/golden.bin`. Each case should report `PASS`. All threads write to the same path, so the comparison checks only the file left by the last writer. It cannot verify every rank individually.

## Related documentation

[Operator overview](../../../docs/en/operators.md) · [`ascend950_allgather_matmul_with_local_optional_backend.hpp` template](../../../docs/en/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) · [SHMEM backend](../ascend950_allgather_matmul_shmem/README_en.md)
