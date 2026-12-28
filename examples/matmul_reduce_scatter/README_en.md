# MatMul + ReduceScatter

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank computes `Aᵢ × Bᵢ`. The ranks sum corresponding elements and split the result evenly into `RankSize` row blocks. Rank `r` keeps block `r`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE GET to fetch its assigned row blocks from SHMEM on each rank, reduces them and writes the result locally. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | Local right matrix in row-major order. |
| `D` | Output | `[M / RankSize, N]` | FP16 | Rank `r` keeps a contiguous shard starting at zero-based row `r × (M / RankSize)`. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `M` is the total row count before sharding and must be divisible by `RankSize`. The host also requires `AIC count × commInterval` to be divisible by `RankSize`. This sample uses `commInterval = 10`.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

Each rank writes its shard to the shared `output/output.bin` at the corresponding row offset. The script uses [verify_result.py](../utils/verify_result.py) to compare the result with the full `output/golden.bin`. Each check should report `PASS`.

### Optional verification with two references

After loading SHMEM and setting up a working `torch_npu` environment, run the following commands in the sample directory to check the same CSV cases against CPU FP32 and ACLNN FP16 references.

```bash
source ../../3rdparty/shmem/install/set_env.sh
bash scripts/run_double_golden_verify.sh 6,7
```

## Related documentation

[`matmul_reduce_scatter.hpp` template](../../docs/en/api/dgemm/kernel/matmul_reduce_scatter.md) · [Operator overview](../../docs/en/operators.md)
