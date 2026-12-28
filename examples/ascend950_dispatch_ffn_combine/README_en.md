# Ascend 950 Dispatch + FFN + Combine

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each selected expert processes a token through two MXFP8 grouped matrix multiplications with SwiGLU and dynamic quantization between them. The BF16 expert results return to their source rank, which combines them using gate weights and restores the original token order.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Dispatch uses MTE GET to gather packed quantized tokens and scales. Combine uses MTE to write results back to the source rank's SHMEM receive buffer. |

## Sample parameters

`M` is the number of tokens per rank, `K` the feature width and `N` the output width of the first FFN stage. `RankSize` is the number of NPUs, `T = TOPK` and `L = expert_num / RankSize`. The table uses tensor names and storage shapes from the PyTorch entry point.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `x` | Input | `[M, K]` | BF16 | Local input tokens. |
| `expert_idx` | Input | `[M, T]` | INT32 | T distinct global expert IDs per row. |
| `gate_weight` | Input | `[M, T]` | FP32 | Combine weight for each routing slot. |
| `w1` | Input | `[L, N, K]` | FP8 E4M3 | One set of up-projection weights per local expert. |
| `w1_scale` | Input | `[L, N, K/32]` | FP8 E8M0 | Groups of 32 values along K. |
| `w2` | Input | `[L, K, N/2]` | FP8 E4M3 | Down-projection weights. The input width after SwiGLU is N/2. |
| `w2_scale` | Input | `[L, K, N/64]` | FP8 E8M0 | Groups of 32 values along N/2. |
| `y` | Output | `[M, K]` | BF16 | Combined output in the original input row order. |

`x`, output `y` and routing tensors use contiguous `RowMajor` storage. PyTorch keeps the three-dimensional shapes listed above, while the kernel interprets each expert's `w1` and `w2` weights as `ColumnMajor`.

## Constraints

- `M`, `K` and `N` must be positive integers. `K` must be a multiple of 256 and `N` a multiple of 512.
- `expert_num >= TOPK` and `expert_num` must be divisible by the number of ranks.
- `device_id_list` may contain up to 8 NPUs.

## Build, run and verify

Follow the [repository README](../../README_en.md) to load CANN and set up CATLASS and SHMEM. Check that `3rdparty/shmem/install/set_env.sh` is available. Data generation requires NumPy, SciPy and a version of PyTorch that supports `torch.float8_e8m0fnu`. If `torch_npu` imports successfully, the reference generator performs routing and inverse reordering on the first NPU. Otherwise, it performs those steps on the CPU.

From the repository root, build `build/bin/ascend950_dispatch_ffn_combine` and run it on devices 0 and 1 with 16 global experts.

```bash
cd examples/ascend950_dispatch_ffn_combine
bash scripts/build.sh
bash scripts/run.sh 0,1 16
```

Run `bash scripts/run.sh device_id_list [expert_num]`. Pass comma-separated NPU IDs in `device_id_list`. `expert_num` defaults to 16. For each `M,K,N` row in [scripts/test_shapes.csv](scripts/test_shapes.csv), the script generates inputs and reference data and starts one process per NPU.

### Runtime settings

| Environment variable | Description | Default |
| --- | --- | --- |
| `TOPK` | Experts selected per token | `6` |
| `GMM1_M_TILE` | Tile size along M for the first grouped matrix multiplication, either 128 or 256 | `128` |
| `ROUTING_MODE` | Routing distribution, either `random` or `balanced` | `random` |
| `CSV_FILE` | Custom test case file | `scripts/test_shapes.csv` |
| `EXEC_BIN` | Custom executable path | `build/bin/ascend950_dispatch_ffn_combine` under the repository root |
| `IPPORT` | SHMEM initialization address | `tcp://127.0.0.1:27008` |
| `OUTPUT_FILE_WAIT_RETRIES` | Maximum checks for each rank's output file size to stabilize, at 0.1-second intervals | `600` |

This example runs balanced routing on four NPUs and sets the M tile size for the first matrix multiplication to 256.

```bash
ROUTING_MODE=balanced GMM1_M_TILE=256 bash scripts/run.sh 0,1,2,3 16
```

### Verify the results

In this sample's `output/` directory, the script compares `output_<rank>.bin` with `out_gather_combine_<rank>.bin` for each rank. Each `verify_<rank>.log` should report `PASS`. `run.sh` returns a nonzero status if any process fails, an output file is incomplete at timeout or a comparison fails.

## PyTorch eager integration

With CANN and torch_npu installed, build the PyTorch bindings from the repository root.

```bash
source examples/utils/setup.sh -soc_type Ascend950
cmake -S . -B build-torch -DCATLASS_BISHENG_ARCH=a5 \
  -DCATCCOS_TORCH_EXTENSION=ON -DCATCCOS_BUILD_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-torch --target catccos_torch -j8
export LD_LIBRARY_PATH="$PWD/build-torch/lib:$LD_LIBRARY_PATH"
```

Use one process per rank. Before calling the operator, set `device_id`, `rank` and `world_size`, prepare the inputs listed above and replace `tcp://host:port` with an initialization address reachable by all processes. All processes must initialize, compute and release resources in the same order.

```python
import torch
import torch_npu

torch.npu.set_device(device_id)
torch.ops.load_library("build-torch/lib/libcatccos_torch.so")
torch.ops.catccos.init(rank, world_size, 2 * 1024**3, "tcp://host:port")
y = torch.ops.catccos.ascend950_dispatch_ffn_combine(x, expert_idx, gate_weight, w1, w1_scale, w2, w2_scale)
torch.ops.catccos.finalize()
```

All tensors must reside on the NPU selected by `init` and use contiguous `ACL_FORMAT_ND` storage. The [PyTorch binding](../torch_binding/src/torch_bindings.cpp) checks `M × TOPK × RankSize ≤ INT32_MAX` and the capacities of UB and symmetric memory. Coordinate the call to `finalize` after all ranks finish computing.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_alltoall_gmm.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_alltoall_gmm.md) · [`ascend950_gmm_alltoall.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_gmm_alltoall.md)
