# PyTorch extension

[简体中文](README.md)

With `CATCCOS_TORCH_EXTENSION` enabled, the [build configuration](../CMakeLists.txt) selects one operator for the target architecture and registers it alongside the shared `init` and `finalize` functions in `torch.ops.catccos`.

| Supported hardware | Operator entry point | Inputs and outputs | Sample |
| --- | --- | --- | --- |
| Atlas A2 / A3 | `allgather_matmul(a, b, rank_size)` | FP16 inputs `[M, K]` and `[K, N]` on the same NPU, output `[rank_size × M, N]` | [AllGather + MatMul](../allgather_matmul/README_en.md) |
| Ascend 950PR&950DT series products | `ascend950_dispatch_ffn_combine(x, expert_idx, gate_weight, w1, w1_scale, w2, w2_scale)` | BF16 tokens, routing parameters and MXFP8 weights, producing a BF16 matrix with the same shape as x | [Dispatch + FFN + Combine](../ascend950_dispatch_ffn_combine/README_en.md) |

## Build and call the extension

Install compatible versions of CANN, PyTorch and `torch_npu`. On Atlas A2 / A3, run this two-NPU test from the repository root.

```bash
cd examples/allgather_matmul
bash scripts/build_python.sh
ASCEND_RT_VISIBLE_DEVICES=0,1 bash scripts/run_python.sh 0,1
```

The [run script](../allgather_matmul/scripts/run_python.sh) starts one process per list entry. The [Python sample](../allgather_matmul/scripts/allgather_matmul.py) selects a visible device by rank. Rank 0 writes the result and the script verifies each case. Look for `PASS` on every check and `fail=0` in the summary.

On Ascend 950, follow the sample's [PyTorch eager integration instructions](../ascend950_dispatch_ffn_combine/README_en.md#pytorch-eager-integration) to build `catccos_torch` with `-DCATLASS_BISHENG_ARCH=a5`. All input tensors must reside on the same NPU and use contiguous `ACL_FORMAT_ND` storage.

The registered operators for the two architectures are mutually exclusive at build time. Select the Ascend 950 implementation with `-DCATLASS_BISHENG_ARCH=a5`; otherwise the Atlas A2/A3 implementation is retained.

For `ascend950_dispatch_ffn_combine`, require `K % 256 == 0` and `N % 512 == 0`. The NPU selected by `init()` must be the same device that owns every input tensor.

Use one process per rank. Select the device and call `torch.ops.load_library` to load `lib/libcatccos_torch.so` from the build directory. Then call `torch.ops.catccos.init(rank_id, rank_size, local_mem_size, ip_port)`, the selected operator and `torch.ops.catccos.finalize()` in order. All processes must use the same total rank count and communication address. Specify `local_mem_size` in bytes.

[Operator overview](../../docs/en/operators.md) · [Extension build](CMakeLists.txt) · [Operator registration](src/torch_bindings.cpp) · [Meta shape inference](src/torch_bindings_meta.cpp)
