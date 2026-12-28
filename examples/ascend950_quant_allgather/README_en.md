# Ascend 950 Quant + AllGather

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank quantizes BF16 input to HiF8 using one scale, then gathers the quantized data from every rank. All ranks receive identical output, with block i given by `Y[i*S:(i+1)*S] = HiF8(X_i × scale[0])`.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | The quantization subcore writes to local symmetric SHMEM. The communication subcore waits for readiness flags and uses MTE GET to read the blocks from each source in turn. |

## Sample parameters

`RankSize` is the number of NPUs and `S = M × K × N` is the number of input elements per rank. This sample treats the data as contiguous one-dimensional arrays.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `X` | Input | `[S]` | BF16 | Local input. |
| `scale` | Input | `[1]` | FP32 | A single multiplier for all local elements. This sample uses the same value on all ranks. |
| `Y` | Output | `[RankSize × S]` | HiF8 | S values per block in ascending source rank order. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- The host checks the workload per core. `ceil(S/RankSize)` must not exceed `(2^20 − 1) × 2^20` elements.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load CANN and set up Python dependencies. HiF8 generation requires `en_dtypes.hifloat8`. Run these commands from the repository root.

```bash
cd examples/ascend950_quant_allgather
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh device_list` with comma-separated NPU IDs in `device_list`. The example uses devices 6 and 7.

Specify test cases in [scripts/test_shapes.csv](scripts/test_shapes.csv) in `M,K,N` column order.

### Verify the results

For each row, the script generates inputs and references, launches all ranks and runs [verify_result.py](../utils/verify_result.py). It compares `rank_<rank>_output.bin` with `rank_<rank>_golden.bin` for every rank. Each check should report `PASS`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`quant_allgather.hpp` template](../../docs/en/api/comm/kernel/quant_allgather.md)
