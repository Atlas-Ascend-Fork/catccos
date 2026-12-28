# Ascend 950 Quant + AllToAll

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank splits its input evenly into RankSize blocks. It multiplies block j by the scale for destination j and converts the result to HiF8. With `h = S/RankSize`, block i received by destination j is `Y_j[i*h:(i+1)*h] = HiF8(X_i[j*h:(j+1)*h] × scale[j])`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | The quantization subcore writes blocks to symmetric memory by destination. The receiver waits for ready flags, then uses MTE GET to read its assigned block from each source. |

## Sample parameters

`RankSize` is the number of NPUs and `S = M × K × N` is the number of input elements per rank. This sample treats the data as contiguous one-dimensional arrays.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `X` | Input | `[S]` | BF16 | Equal-length contiguous ranges by destination rank. |
| `scale` | Input | `[RankSize]` | FP32 | One quantization multiplier per destination rank. |
| `Y` | Output | `[S]` | HiF8 | S/RankSize values per source in ascending source rank order. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- `S` must be divisible by `RankSize`. The script generates reference blocks by destination.
- The host checks the workload per core. `ceil(S/RankSize)` must not exceed `(2^20 − 1) × 2^20` elements.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load CANN and set up Python dependencies. HiF8 generation requires `en_dtypes.hifloat8`. Run these commands from the repository root.

```bash
cd examples/ascend950_quant_alltoall
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and references, launches all ranks and runs [verify_result.py](../utils/verify_result.py). It compares `rank_<rank>_output.bin` with `rank_<rank>_golden.bin` for every rank. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`quant_alltoall.hpp` template](../../docs/en/api/comm/kernel/quant_alltoall.md)
