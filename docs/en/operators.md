# Operator List

[简体中文](../zh/operators.md)

[Documentation Home](../README_en.md) · [Quick Start](quickstart.md) · [Host Integration and Kernel Development](operators/implementation_patterns.md)

Select an operator to see its inputs, outputs, supported hardware, constraints, build and run commands, and verification procedure. The last column links to the kernel each example uses. `RankSize` is the number of participating ranks. PUT writes to a peer. GET reads from a peer.

| Task | Where to Start |
| --- | --- |
| Add a collective to an existing MatMul | [Atlas A2 / A3](#atlas) · [Ascend 950](#ascend950) |
| Verify cross-rank transfers of data and scales | [Communication with and without Quantization](#collective) |
| Process variable token counts per expert | [MoE](#moe) |
| Choose SHMEM or HCCL | [Optional Communication Backends](#backend) |
| Call operators from PyTorch | [PyTorch Extension](../../examples/torch_binding/README_en.md) |

The transport column shows the path used by each example.

<a id="atlas"></a>

## 1 Atlas A2 / A3 MatMul Fusion

| Operator Example | Data Type | Hardware | Transport | Kernel |
| --- | --- | --- | --- | --- |
| [AllGather + MatMul](../../examples/allgather_matmul/README_en.md) | FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) |
| [AllGather + MatMul + Dequant](../../examples/allgather_matmul_dequant/README_en.md) | INT8 → FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/allgather_matmul_dequant.md) |
| [AllGather + MatMul + Dequant + Bias](../../examples/allgather_matmul_dequant_bias/README_en.md) | INT8 → FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/allgather_matmul_dequant_bias.md) |
| [AllGather + MatMul (RDMA Write)](../../examples/allgather_matmul_rdma/README_en.md) | FP16 | A2 / A3 | Local MTE, remote RDMA WRITE | [Parameters](api/dgemm/kernel/allgather_matmul_with_rdma_write.md) |
| [AllGather + MatMul (Remote Read)](../../examples/allgather_matmul_remote_read/README_en.md) | FP16 | A2 / A3 | MTE GET | [Remote Read](api/dgemm/kernel/allgather_matmul_with_remote_read.md) · [Local First](api/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.md) |
| [AllGather + MatMul (Shallow Fusion)](../../examples/allgather_matmul_shallow_fusion/README_en.md) | FP16 | A2 | MTE GET | [Parameters](api/dgemm/kernel/allgather_matmul_shallow_fusion.md) |
| [AllGather + MatMul (W4A4)](../../examples/allgather_matmul_w4a4/README_en.md) | INT4 → BF16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/allgather_matmul_w4a4.md) |
| [AllGather + MatMul (Retain Gathered Output)](../../examples/allgather_matmul_with_gather_result/README_en.md) | FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/allgather_matmul_with_gather_result.md) |
| [MatMul + AllReduce](../../examples/matmul_allreduce/README_en.md) | FP16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/matmul_allreduce.md) |
| [MatMul + AllReduce (Shallow Fusion)](../../examples/matmul_allreduce_shallow_fusion/README_en.md) | FP16 | A2 | MTE GET | [Parameters](api/dgemm/kernel/matmul_allreduce_shallow_fusion.md) |
| [MatMul + Dequant + ReduceScatter Write](../../examples/matmul_dequant_reduce_scatter_write/README_en.md) | INT8 → FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/matmul_dequant_reduce_scatter_write.md) |
| [MatMul + ReduceScatter](../../examples/matmul_reduce_scatter/README_en.md) | FP16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/matmul_reduce_scatter.md) |
| [MatMul + ReduceScatter (Shallow Fusion)](../../examples/matmul_reduce_scatter_shallow_fusion/README_en.md) | FP16 | A2 | MTE GET | [Parameters](api/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md) |

<a id="ascend950"></a>

## 2 Ascend 950 MatMul Fusion

| Operator Example | Data Type | Hardware | Transport | Kernel |
| --- | --- | --- | --- | --- |
| [AllGather + MatMul](../../examples/ascend950_allgather_matmul/README_en.md) | FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/ascend950_allgather_matmul.md) |
| [AllGather + MatMul (UDMA)](../../examples/ascend950_allgather_matmul_udma/README_en.md) | FP16 | Ascend 950PR&950DT series products | Local MTE, remote UDMA PUT | [Parameters](api/dgemm/kernel/ascend950_allgather_matmul_with_udma.md) |
| [AllToAll + MatMul](../../examples/ascend950_alltoall_matmul/README_en.md) | FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/ascend950_alltoall_matmul.md) |
| [AllToAll + MatMul (Windowed Fusion)](../../examples/ascend950_alltoall_matmul_fused/README_en.md) | MXFP8 / BF16 → BF16 | Ascend 950PR&950DT series products | Direct local reads, intra-group UDMA, inter-group RDMA | [Parameters](api/dgemm/kernel/ascend950_alltoall_matmul_fused.md) · [Global Barrier](api/comm/kernel/ascend950_hierarchical_barrier.md) |
| [MXFP4 AllGather + MatMul](../../examples/ascend950_fp4_mx_allgather_matmul/README_en.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/mx_allgather_matmul.md) |
| [MXFP4 MatMul + ReduceScatter](../../examples/ascend950_fp4_mx_matmul_reduce_scatter/README_en.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md) |
| [MXFP8 AllGather + MatMul](../../examples/ascend950_fp8_mx_allgather_matmul/README_en.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/mx_allgather_matmul.md) |
| [MatMul + AllToAll](../../examples/ascend950_matmul_alltoall/README_en.md) | FP16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/ascend950_matmul_alltoall.md) |
| [MatMul + ReduceScatter](../../examples/ascend950_matmul_reduce_scatter/README_en.md) | FP16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/matmul_reduce_scatter_tla.md) |
| [MatMul + ReduceScatter (UDMA)](../../examples/ascend950_matmul_reduce_scatter_udma/README_en.md) | FP16 | Ascend 950PR&950DT series products | Local MTE, remote UDMA GET | [Parameters](api/dgemm/kernel/matmul_reduce_scatter_udma_tla.md) |
| [MXFP8 AllToAll + MatMul (Split K, URMA)](../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README_en.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT series products | UDMA PUT | [Split K](api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.md) · [Local Atomic Add](api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.md) |
| [MXFP8 MatMul + AllToAll (Split along N)](../../examples/ascend950_mxfp8_matmul_alltoall/README_en.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT series products | UDMA GET | [Parameters](api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md) |
| [MXFP8 MatMul + ReduceScatter](../../examples/ascend950_mxfp8_matmul_reduce_scatter/README_en.md) | MXFP8 E5M2 → BF16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md) |
| [QuantMatmul + AllToAll](../../examples/ascend950_quant_matmul_alltoall/README_en.md) | MXFP8 / MXFP4 / BF16 → BF16 | Ascend 950PR&950DT series products | Direct local writes, intra-group UDMA, inter-group RDMA | [Parameters](api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) · [Global Barrier](api/comm/kernel/ascend950_hierarchical_barrier.md) |

<a id="collective"></a>

## 3 Communication with and without Quantization

| Operator Example | Data Type | Hardware | Transport | Kernel |
| --- | --- | --- | --- | --- |
| [Hierarchical AllToAll](../../examples/ascend950_hierarchical_alltoall/README_en.md) | FP8 E4M3 + E8M0 | Ascend 950PR&950DT series products | Local MTE, intra-group UDMA, inter-group RDMA | [Parameters](api/comm/kernel/ascend950_hierarchical_alltoall.md) · [Global Barrier](api/comm/kernel/ascend950_hierarchical_barrier.md) |
| [MX Quant + AllGather](../../examples/ascend950_mx_quant_allgather/README_en.md) | BF16 → MXFP8 / MXFP4 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/comm/kernel/mx_quant_allgather.md) |
| [Quant + AllGather](../../examples/ascend950_quant_allgather/README_en.md) | BF16 → HiF8 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/comm/kernel/quant_allgather.md) |
| [Quant + AllToAll](../../examples/ascend950_quant_alltoall/README_en.md) | BF16 → HiF8 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/comm/kernel/quant_alltoall.md) |

<a id="moe"></a>

## 4 MoE and Grouped MatMul

### 4.1 Atlas A2 / Atlas A3

| Operator Example | Data Type | Hardware | Transport | Kernel |
| --- | --- | --- | --- | --- |
| [AllToAllV + GMM v2](../../examples/alltoallv_gmm_v2/README_en.md) | FP16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/alltoallv_gmm_v2.md) |
| [AllToAllV + GroupedMatMul](../../examples/alltoallv_grouped_matmul/README_en.md) | FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/alltoallv_grouped_matmul.md) |
| [Dispatch + FFN + Combine](../../examples/dispatch_ffn_combine/README_en.md) | BF16 | A2 / A3 | MTE GET / PUT | [Input](api/dgemm/kernel/alltoallv_gmm_v2.md) · [Output](api/dgemm/kernel/gmm_alltoallv_v2.md) |
| [Dispatch + GMM](../../examples/dispatch_gmm/README_en.md) | FP16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/alltoallv_gmm_v2.md) |
| [Dispatch + GMM + Dequant + SwiGLU](../../examples/dispatch_gmm_dequant_swiglu/README_en.md) | BF16, INT8 → BF16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/alltoallv_gmm_dequant_v2.md) |
| [Dispatch + GMM + SwiGLU](../../examples/dispatch_gmm_swiglu/README_en.md) | BF16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/alltoallv_gmm_v2.md) |
| [GMM + AllToAllV v2](../../examples/gmm_alltoallv_v2/README_en.md) | FP16 | A2 / A3 | MTE PUT | [Parameters](api/dgemm/kernel/gmm_alltoallv_v2.md) |
| [GroupedMatMul + AllToAllV](../../examples/grouped_matmul_alltoallv/README_en.md) | FP16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/grouped_matmul_alltoallv.md) |
| [GroupedMatMul + AllToAllV (Small M)](../../examples/grouped_matmul_alltoallv_small_m/README_en.md) | FP16 | A2 | MTE PUT | [Parameters](api/dgemm/kernel/grouped_matmul_alltoallv_small_m.md) |
| [GroupedMatMul + AllToAllV (TLA)](../../examples/grouped_matmul_alltoallv_tla/README_en.md) | FP16 | A2 / A3 | MTE GET | [Parameters](api/dgemm/kernel/grouped_matmul_alltoallv_tla.md) |

### 4.2 Ascend 950PR&950DT series products

| Operator Example | Data Type | Hardware | Transport | Kernel |
| --- | --- | --- | --- | --- |
| [AllToAllV + GroupedMatMul](../../examples/ascend950_alltoallv_grouped_matmul/README_en.md) | FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/ascend950_alltoallv_grouped_matmul.md) |
| [Dispatch](../../examples/ascend950_dispatch/README_en.md) | BF16 → INT8 | Ascend 950PR&950DT series products | MTE PUT | [Staged](api/comm/kernel/ascend950_dispatch.md) · [Direct](api/comm/kernel/ascend950_dispatch_direct.md) |
| [Dispatch + FFN + Combine](../../examples/ascend950_dispatch_ffn_combine/README_en.md) | BF16 / MXFP8 E4M3 → BF16 | Ascend 950PR&950DT series products | MTE GET / PUT | [Dispatch](api/dgemm/kernel/ascend950_alltoall_gmm.md) · [Return](api/dgemm/kernel/ascend950_gmm_alltoall.md) |
| [MXFP4 AllToAllV + GroupedMatMul](../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README_en.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/mx_alltoallv_group_matmul.md) |
| [MXFP4 GroupedMatMul + AllToAllV](../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README_en.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/grouped_matmul_alltoallv_mx.md) |
| [MXFP8 AllToAllV + GroupedMatMul](../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README_en.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT series products | MTE PUT | [Parameters](api/dgemm/kernel/mx_alltoallv_group_matmul.md) |
| [MXFP8 GroupedMatMul + AllToAllV](../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README_en.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/grouped_matmul_alltoallv_mx.md) |
| [GroupedMatMul + AllToAllV](../../examples/ascend950_grouped_matmul_alltoallv/README_en.md) | FP16 | Ascend 950PR&950DT series products | MTE GET | [Parameters](api/dgemm/kernel/grouped_matmul_alltoallv_tla.md) |

<a id="backend"></a>

## 5 Optional Communication Backends

[Backend Selection and Launch](../../examples/allgather_matmul_optional_backend/README_en.md)

| Operator Example | Data Type | Hardware | Transport | Kernel |
| --- | --- | --- | --- | --- |
| [AllGather + MatMul (HCCL Backend)](../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) | FP16 | A3 | HCCL Window + MTE PUT | [Parameters](api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) |
| [AllGather + MatMul (SHMEM Backend)](../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README_en.md) | FP16 | A2 / A3 | SHMEM + MTE PUT | [Parameters](api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) |
| [AllGather + MatMul (HCCL)](../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/README_en.md) | FP16 | Ascend 950PR&950DT series products | HCCL (CCU AllGather) | [Parameters](api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) |
| [AllGather + MatMul (SHMEM)](../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/README_en.md) | FP16 | Ascend 950PR&950DT series products | SHMEM + MTE PUT | [Parameters](api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) |

## 6 Other Resources

[PyTorch Extension](../../examples/torch_binding/README_en.md) covers operator registration and calls from Python.
