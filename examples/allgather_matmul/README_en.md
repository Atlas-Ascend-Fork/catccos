# AllGather + MatMul

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank concatenates the rows of A in source rank order and multiplies the result by its local B. The slice `C[i × M : (i + 1) × M, :]` holds `Aᵢ × B` for source rank `i`.

With two NPUs, `M = 1024`, `K = 256` and `N = 1024`, C has shape `[2048, 1024]` on each NPU. With `m0 = 128` and `commInterval = 3`, each source sends 384, 384 and 256 rows in three rounds, alternating between receive slots 0, 1 and 0. See the [two-rank example and double-buffered pipeline](../../docs/en/design/pipeline.md).

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 series products and Atlas A3 series products (for example, Atlas 800T A2 and Atlas 800T A3) | The AIV uses MTE PUT to write row blocks of A to the SHMEM receive buffers on other NPUs. The AIC can read the local A directly and process remote blocks as they become available. |

![AllGather and MatMul data flow by round on two NPUs](../../docs/en/images/allgather_matmul.svg)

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
- When increasing K or the rank count, use `CheckCocTilingParams` on the host to check that the symmetric memory can hold two rounds of received data padded along K.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/allgather_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

[gen_data.py](../utils/gen_data.py) generates identical A and B matrices for all ranks. All ranks write to the same output file. The script runs [verify_result.py](../utils/verify_result.py) to compare `out/output.bin` with `out/golden.bin`. Each check should report `PASS`.

### Optional PyTorch extension

Install compatible versions of `torch` and `torch_npu`, then run these commands in the sample directory. `run_python.sh` determines the number of NPUs from the list length. Python selects a visible device by rank. This example uses `ASCEND_RT_VISIBLE_DEVICES` to map physical devices 6 and 7 to 0 and 1.

```bash
bash scripts/build_python.sh
ASCEND_RT_VISIBLE_DEVICES=6,7 bash scripts/run_python.sh 0,1
```

## Related documentation

[`allgather_matmul_with_local_mm_opt.hpp` template](../../docs/en/api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) · [Operator overview](../../docs/en/operators.md)
