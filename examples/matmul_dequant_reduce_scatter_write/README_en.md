# MatMul + Dequant + ReduceScatter Write

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank performs INT8 matrix multiplication. Only rank 0 adds the column bias. After applying row and column scales, the ranks sum the dequantized results and split the sum evenly by row, retaining one shard each.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 and A3 series (Atlas A2 / Atlas A3) | The AIV uses MTE PUT to write dequantized results to the destination's SHMEM shard and FP16 atomic additions to reduce them. After synchronization, each rank copies its shard to output D. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `x1` | Input | `[M, K]` | INT8 | Local left matrix in row-major order. |
| `x2` | Input | `[K, N]` | INT8 | Local right matrix in row-major order. |
| `scaleX1` | Input | `[M]` | FP32 | One scale per input row. |
| `scaleX2` | Input | `[N]` | FP32 | One scale per output column. |
| `bias` | Input | `[N]` | INT32 | Only rank 0 reads and adds this bias before dequantization. |
| `D` | Output | `[M / RankSize, N]` | FP16 | Contiguous rows assigned to this rank after reduction. |

## Constraints

- `M`, `K` and `N` must be positive integers. `run.sh` supports up to 8 ranks on a single host.
- M counts rows before sharding. Both `M` and `AIC count × 10` must be divisible by `RankSize`. Devices must support FP16 atomic addition across ranks.
- Generating both references requires a working `torch_npu` environment. Input files include `x1_gm_rank<rank>.bin`, `x2_gm_rank<rank>.bin`, `scale_x1_gm.bin`, `scale_x2_gm.bin` and `bias_gm.bin`.

## Build, run and verify

Follow the [repository README](../../README_en.md) to set up the environment. Run these commands from the repository root.

```bash
cd examples/matmul_dequant_reduce_scatter_write
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Run `bash scripts/run.sh <device_list>` with a comma-separated list of device IDs in `device_list`.

Specify test cases in [test_shapes.csv](scripts/test_shapes.csv) using the column order `M,K,N`. The script generates inputs and reference results for each row.

### Verify the results

Each rank writes its segment to `output/output.bin` at the offset for its rank. The script runs `verify_result.py --golden_low` to compare the result with the FP32 reference `golden_fp32.bin` and ACLNN FP16 reference `golden_aclnn.bin`. Each check should report `PASS`.

### Optional manual launch

From the sample directory, run `../../build/bin/matmul_dequant_reduce_scatter_write rank_size rank_id ip_port M N K data_path [device_id_list]`. Omitting the device list selects `0 … rank_size - 1`.

The following commands generate both references for `M = 512` and `N = K = 1024` in a separate directory, launch two ranks concurrently and verify the results.

```bash
source ../../3rdparty/shmem/install/set_env.sh
data_path=$(mktemp -d)
python3 ../utils/gen_double_golden_data_mmdqrs.py mmdqrs 1 2 512 1024 1024 0 0 "$data_path"
for rank in 0 1; do
    ../../build/bin/matmul_dequant_reduce_scatter_write 2 "$rank" tcp://127.0.0.1:8734 512 1024 1024 "$data_path" 0,1 &
done
wait
python3 ../utils/verify_result.py "$data_path/output.bin" "$data_path/golden_fp32.bin" 1 512 1024 1024 --golden_low="$data_path/golden_aclnn.bin"
```

## Related documentation

[`matmul_dequant_reduce_scatter_write.hpp` template](../../docs/en/api/dgemm/kernel/matmul_dequant_reduce_scatter_write.md) · [Operator overview](../../docs/en/operators.md)
