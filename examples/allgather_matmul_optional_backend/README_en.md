# AllGather + MatMul with a choice of communication backends

[简体中文](README.md)

All four samples perform the same FP16 computation. Each rank contributes A of shape `[M, K]`, gathers the blocks in source rank order and multiplies the result by its local B of shape `[K, N]`. Each rank gets C of shape `[RankSize × M, N]`, where `RankSize` is the number of participating NPUs.

## Choose a sample

| Supported hardware | Backend | Communication path | Script limit per host | Sample |
| --- | --- | --- | --- | --- |
| Atlas A2 / A3 | SHMEM | MTE PUT to remote symmetric memory | 8 NPUs | [allgather_matmul_shmem](allgather_matmul_shmem/README_en.md) |
| Atlas A3 series products | HCCL | MTE PUT to remote HCCL windows | 16 NPUs | [allgather_matmul_hccl](allgather_matmul_hccl/README_en.md) |
| Ascend 950PR&950DT series products | SHMEM | MTE PUT to remote symmetric memory | 8 NPUs | [ascend950_allgather_matmul_shmem](ascend950_allgather_matmul_shmem/README_en.md) |
| Ascend 950PR&950DT series products | HCCL | The CCU runs HCCL AllGather and writes to the local workspace | 16 NPUs | [ascend950_allgather_matmul_hccl](ascend950_allgather_matmul_hccl/README_en.md) |

## Source layout

```text
allgather_matmul_optional_backend/
├── allgather_matmul_shmem/                 # SHMEM + MTE PUT variant
├── ascend950_allgather_matmul_shmem/       # Ascend 950 SHMEM variant
├── allgather_matmul_hccl/                  # HCCL custom-operator variant
└── ascend950_allgather_matmul_hccl/        # Ascend 950 HCCL variant
```

## Build, run and verify

Follow the [quick start guide](../../docs/en/quickstart.md) to set up the environment. From the repository root, enter the subdirectory you selected above. This example runs the SHMEM variant for Atlas A2 / A3 on two NPUs.

```bash
cd examples/allgather_matmul_optional_backend/allgather_matmul_shmem
bash scripts/build.sh
bash scripts/run.sh 0,1
```

The SHMEM variants use the repository's CMake targets. Each HCCL variant has a standalone build script that uses `msopgen` to generate a custom operator package. Each run script reads its own `scripts/test_shapes.csv`. Every case should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [Atlas A2 / A3 kernel template](../../docs/en/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) · [Ascend 950 kernel template](../../docs/en/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md)
