# Ascend 950 AllGather + MatMul (SHMEM)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A from all sources and multiplies the result by its local weights B. On destination rank `j`, row block `i` satisfies `C_j[i*M:(i+1)*M, :] = A_i @ B_j`. Each rank contributes up to `m0 × commInterval = 128 × 3 = 384` rows per round and sends only the remaining rows in the last round.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | SHMEM with MTE PUT. `Arch::ShmemComm` resolves the symmetric addresses on each rank. Communication cores stage local row blocks of A through UB and write them to GM on each NPU. After all ranks synchronize, the matrix cores read the data for this round. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank. All matrices use row-major storage.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Row block contributed by this rank. |
| `B` | Input | `[K, N]` | FP16 | Local weights that stay on this rank. |
| `C` | Output | `[RankSize × M, N]` | FP16 | M rows per source in ascending source rank order. |

## Constraints

- Use 1 to 8 NPUs on a single host. `M`, `K` and `N` must be positive integers, with identical shapes on all ranks.
- Each row in symmetric memory is aligned to 32 bytes. Write input files using the original K. When increasing K or the rank count, use the [host check](ascend950_allgather_matmul_shmem_host.h) to confirm the symmetric memory can hold each round of data.
- The run script sources `3rdparty/shmem/install/set_env.sh` from the repository and initializes communication at `tcp://127.0.0.1:8788`. Make sure the SDK matches the one used at build time and the port is free.

## Build, run and verify

Follow the [repository README](../../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

```bash
cd examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem
bash scripts/build.sh
bash scripts/run.sh 0,1
```

The executable is `build_a5/bin/ascend950_allgather_matmul_shmem` under the repository root. Pass comma-separated NPU IDs to `bash scripts/run.sh device_list`. This example starts one process each on devices 6 and 7.

### Verify the results

Specify `M,K,N` in [scripts/test_shapes.csv](scripts/test_shapes.csv). For each row, the script generates a common A and B for all ranks. After all processes exit successfully, it runs [verify_result.py](../../utils/verify_result.py) to compare `out/output.bin` from rank 0 with `out/golden.bin`. Each case should report `PASS`. The numerical check covers the full result on rank 0.

## Related documentation

[Operator overview](../../../docs/en/operators.md) · [`ascend950_allgather_matmul_with_local_optional_backend.hpp` template](../../../docs/en/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) · [HCCL backend](../ascend950_allgather_matmul_hccl/README_en.md)
