# Ascend 950 MXFP8 AllToAll + MatMul (Split K, URMA)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each source holds a shard of A along K and splits it evenly along M among the destinations. Rank j gathers segment j from every source, matches each segment to the corresponding K shard of B, computes the partial products and accumulates them along K.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | UDMA PUT (URMA) writes A and `aScale` separately to the destination's symmetric memory. B and `bScale` stay local. |

## Sample parameters

`RankSize` is the number of participating NPUs and `localK` is the number of columns in each rank's input A. The full reduction dimension is `K = RankSize × localK`. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, localK]` | MXFP8 E4M3 | Row-major, with a different K shard on each rank. |
| `B` | Input | `[K, N]` | MXFP8 E4M3 | Column-major, stored as `[N, K]` in GM. |
| `aScale` | Input | `[M, localK/32]` | FP8 E8M0 | Groups of 32 values along localK in each row of A. |
| `bScale` | Input | `[K/32, N]` | FP8 E8M0 | Groups of 32 values along the full K dimension in each column of B. |
| `C` | Output | `[M/RankSize, N]` | FP16 | This rank's M/RankSize rows after accumulation across all K shards. |

The columns in `test_shapes.csv` are `M,localK,N`. `M` is the per-rank row count before communication, the valid output has `M/RankSize` rows, and the second column is the per-rank K shard `localK`. The full reduction dimension is `fullK = RankSize × localK`.

## Constraints

- The header of [test_shapes.csv](scripts/test_shapes.csv) is `M,K,N`. Enter `localK` in the second column. All three dimensions must be positive integers.
- `M` must be divisible by `RankSize` and `localK` must be a multiple of 512. Adjacent groups store their MX scales in pairs.
- The run script supports up to 8 NPUs. `RankSize` must not exceed the launch parameter `blockNum`.

## Implementation options

| Implementation | Build and run options | Description |
| --- | --- | --- |
| Default | `default` | Accumulate results across K shards before writing the output |
| Atomic accumulation | `local_atomic` | Write the local shard's result directly to the output and accumulate other ranks' results with FP16 atomic additions |

Atomic accumulation rounds FP16 values differently from the default implementation. The run script uses the reference for the selected implementation.

## Source layout

```text
ascend950_mxfp8_alltoall_matmul_split_k_urma/
├── ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h  # Split-K kernel instantiation
├── ascend950_mxfp8_alltoall_matmul_split_k_urma_host.h    # Host arguments and output layout
├── main.cpp                                               # Input, launch and verification
└── scripts/                                               # Build, run and reference-data scripts
```

## Build, run and verify

Follow the [repository README](../../README_en.md) to load CANN. Reference generation also requires `torch_npu.npu_quant_matmul`. Build and run the default implementation from the repository root.

```bash
cd examples/ascend950_mxfp8_alltoall_matmul_split_k_urma
bash scripts/build.sh
bash scripts/run.sh 0,1,2,3
```

Use these commands for the atomic accumulation implementation.

```bash
bash scripts/build.sh local_atomic
CATCCOS_SPLIT_K_URMA_VARIANT=local_atomic bash scripts/run.sh 0,1,2,3
```

This command builds both implementations.

```bash
bash scripts/build.sh all
```

Pass a comma-separated list of device IDs to the run script.

```bash
bash scripts/run.sh 12,13,14,15
```

## Verify the results

For each test shape, `scripts/run.sh` generates inputs and references, runs the operator across ranks and checks numerical accuracy.
The default implementation uses `golden_<rank>.bin`. The `local_atomic` implementation also reads `golden_local_atomic_<rank>.bin`. Confirm that every rank reports `PASS`. Any failed check causes the script to exit with a nonzero status.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_alltoall_matmul_split_k_urma.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.md) · [`ascend950_alltoall_matmul_split_k_urma_local_atomic.h` template](../../docs/en/api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.md)
