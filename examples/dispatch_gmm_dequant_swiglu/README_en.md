# Dispatch + GMM + Dequant + SwiGLU

[简体中文](README.md)

[main.cpp](main.cpp)

## Overview

Each rank expands and reorders local tokens according to `expertIdx`. During routing it dynamically quantizes each BF16 token to INT8. It performs INT8 grouped matrix multiplication by local expert, applies per-column scales to produce FP16 intermediates, then applies per-token scales and SwiGLU.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | AllGather first collects token counts per expert. MTE GET then fetches the INT8 tokens and per-token scales needed by the local experts from each source rank's SHMEM. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. `M` counts the original local tokens and `topK = 4`. `T` counts tokens actually received by local experts, up to `4 × RankSize × M`. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | BF16 | Original local tokens in row-major order. |
| `expertIdx` | Input | `[M, 4]` | INT32 | Global expert IDs for each token. |
| `B` | Input | `[L, K, N]` | INT8 | Row-major weights for each local expert. |
| `scale` | Input | `[L, N]` | UINT64 | Encoded per-column dequantization scales for each expert. |
| `D` | Output | `[T, N / 2]` | BF16 | Activation results for local experts. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Each token has four routing slots. The expert parallelism degree equals `RankSize`. `E ≥ 4` and E must be divisible by `RankSize`.
- N is the number of output columns from the first matrix multiplication and must be even. SwiGLU halves the column count.
- The output file reserves `4 × RankSize × M` rows. Only the first T rows contain valid results for local experts.
- The [data generator](../utils/gen_data_dispatch_gmm_dequant_swiglu.py) calls `torch_npu.npu_moe_init_routing_v2` and requires an available NPU. Routing produces the per-token scales.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/dispatch_gmm_dequant_swiglu
bash scripts/build.sh
bash scripts/run.sh 0,1 4
```

Run `bash scripts/run.sh <device_list> [expert_num]`. The length of `device_list` determines the number of NPUs. The script fixes `FIRST_NPU` at 0 and uses visible devices `0 … RankSize - 1` in sequence. The optional `expert_num` defaults to 4.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script uses [verify_result.py](../utils/verify_result.py) to compare `output/output_<rank>.bin` with `output/golden_<rank>.bin` on each rank. Each check should report `PASS`.

## Related documentation

[`alltoallv_gmm_dequant_v2.hpp` template](../../docs/en/api/dgemm/kernel/alltoallv_gmm_dequant_v2.md) · [Operator overview](../../docs/en/operators.md)
