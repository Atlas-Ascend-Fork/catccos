# Ascend 950 MXFP8 MatMul + AllToAll (split along N)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank applies the scales to dequantize its MXFP8 inputs, computes the logical product `C_i = A_i @ B` and splits it evenly along N. With `w = N/RankSize`, destination j gathers column block j from each source. Its output satisfies `D_j[i*M:(i+1)*M, :] = C_i[:, j*w:(j+1)*w]`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Each rank keeps its local column block and uses UDMA GET to fetch the required blocks from symmetric memory on other ranks. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | MXFP8 E4M3 | A distinct row shard on each rank. |
| `B` | Input | `[K, N]` | MXFP8 E4M3 | Identical row-major weights on all ranks. |
| `aScale` | Input | `[M, K/32]` | FP8 E8M0 | Each group of 32 values along K in a row of A shares one scale. |
| `bScale` | Input | `[K/32, N]` | FP8 E8M0 | Each group of 32 values along K in a column of B shares one scale. |
| `D` | Output | `[RankSize × M, N/RankSize]` | FP16 | Block i corresponds to the M rows from source i. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `run.sh` skips cases where either M or N is not divisible by RankSize. The current `main.cpp` selects `N0=256`, so `N/RankSize` must also be a multiple of 256 to keep each matrix tile within one destination's column range.
- The host requires `AIC count × commInterval` to be divisible by `RankSize`. This sample uses `commInterval=3`.
- Use a multiple of 64 for `K` to match the data generator. Adjacent groups store their scales in pairs. The storage shapes of `aScale` and `bScale` are `[M, K/64, 2]` and `[K/64, N, 2]`, respectively.

### Split dimension

The current [template instantiation](ascend950_mxfp8_matmul_alltoall_device.h) selects `MatmulAllToAllMxSliceN` and the [run script](scripts/run.sh) uses the [reference for splitting along N](scripts/gen_data_slice_n.py). The separate [script for splitting along M](scripts/gen_data_slice_m.py) splits each product into `[M/RankSize, N]` row blocks and concatenates them into `[M, N]`. The two layouts have the same element count but different orders. Changing only the reference script leaves the kernel's split dimension unchanged.

## Source layout

```text
ascend950_mxfp8_matmul_alltoall/
├── ascend950_mxfp8_matmul_alltoall_device.h  # Kernel and communication template instantiation
├── ascend950_mxfp8_matmul_alltoall_host.h    # Host arguments and operator wrapper
├── main.cpp                                  # Input, launch and verification
└── scripts/                                  # Build, run and reference-data scripts
```

## Build, run and verify

Follow the [repository README](../../README_en.md) to load the CANN environment and set up Python dependencies. Run these commands from the repository root.

The build script clears `build/` in the repository root. Save any artifacts you need before running it.

```bash
cd examples/ascend950_mxfp8_matmul_alltoall
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and reference results, launches all ranks and runs [verify_result.py](../utils/verify_result.py). Each rank's `output_<rank>.bin` must match its corresponding `golden_<rank>.bin`. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_matmul_alltoall_mx_slice_n.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md)
