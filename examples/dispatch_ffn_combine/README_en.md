# Dispatch + FFN + Combine

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

The routing table expands each token into four rows. Each rank processes rows assigned to its local experts through grouped matrix multiplication, SwiGLU and a second grouped matrix multiplication. It sends the results back to their source rank, which applies gate weights to combine them into the original M rows.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | AllGather first collects expert counts from every rank. Dispatch reads tokens from the sources with MTE GET. Combine uses MTE PUT to return the second matrix multiplication's results to the sources. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. `M` counts the original local tokens and `topK = 4`. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | BF16 | Original tokens. |
| `expertIdx` | Input | `[M, 4]` | INT32 | Global expert IDs for each token. |
| `B` | Input | `[L, K, N]` | BF16 | Weights for the first grouped matrix multiplication. |
| `B2` | Input | `[L, N / 2, K]` | BF16 | Weights for the second grouped matrix multiplication. |
| `probs` | Input | `[M, 4]` | FP32 | Gate weights in routing slot order. |
| `D` | Output | `[M, K]` | BF16 | Combined results in the original token order. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- Each token has four routing slots. The expert parallelism degree equals `RankSize`. `E ≥ 4` and E must be divisible by `RankSize`.
- N is the number of output columns from the first matrix multiplication and must be even. SwiGLU halves the column count.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/dispatch_ffn_combine
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list> [expert_num]`. The first ID in `device_list` selects the starting NPU and the list length determines the number of NPUs. Specify consecutive IDs. The optional `expert_num` defaults to 4.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

The script uses [verify_result.py](../utils/verify_result.py) to compare `output/output_<rank>.bin` with `output/out_gather_combine_<rank>.bin` on each rank. Each check should report `PASS`.

### Four and eight NPUs

For eight NPUs, specify the expert count explicitly, for example 8. Regenerate the data and check workspace capacity after changing the rank count or shape.

```bash
bash scripts/run.sh 0,1,2,3
bash scripts/run.sh 0,1,2,3,4,5,6,7 8
```

### Routing and workspace

The [device implementation](dispatch_ffn_combine_device.h) uses `WorkspaceInfo` to manage local and symmetric memory.

- `moe_init_routing_v2` produces `expandedRowIdx`, `tokensPerExpert` and the reordered `symmetricA`. The first GMM reads `symmetricA` directly, so the caller may pass a null pointer for `gmA`.
- Routing and the first GMM reuse local workspace in sequence. Both GMMs and SwiGLU synchronize using inter-core flags. The host's `GetWorkspaceSize` must account for intermediate results and count tables. When adding ranks, check capacity for up to `4 × M × RankSize` rows.
- Returned results reuse the `[4 × M, K]` region of `symmetricA`. `MoeTokenUnpermute` restores the order using `expandedRowIdx`, multiplies each token's four rows by the corresponding `probs` and sums them.

If an entire row is incorrect, check the following files in `output/` in order. Start with `in_routing_matrix_a_<rank>.bin` and `in_routing_expert_idx_<rank>.bin`, then the weights `in_gmm_matrix_b_<rank>.bin` and `in_gmm_matrix_b2_<rank>.bin`, followed by `in_gather_gate_weight_<rank>.bin`. Finally, inspect the expanded indices and return buffer.

If the build environment is inactive, load CANN from its installation directory and check `ASCEND_HOME_PATH`, `LD_LIBRARY_PATH` and `PYTHONPATH`.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## Related documentation

[`alltoallv_gmm_v2.hpp` template](../../docs/en/api/dgemm/kernel/alltoallv_gmm_v2.md) · [`gmm_alltoallv_v2.hpp` template](../../docs/en/api/dgemm/kernel/gmm_alltoallv_v2.md) · [Operator overview](../../docs/en/operators.md)
