# 算子清单

[English](../en/operators.md)

[文档首页](../README.md) · [快速开始](quickstart.md) · [Host 组装与 Kernel 开发](operators/implementation_patterns.md)

点击算子名称查看输入输出、支持机型、约束、编译运行命令和校验方法。最后一列链接到实际使用的 Kernel。`RankSize` 是参与通信的总卡数，PUT 表示本卡写对端，GET 表示本卡读对端。

| 选择场景 | 入口 |
| --- | --- |
| 在已有的矩阵乘上增加集合通信 | [Atlas A2 / A3](#atlas) · [Ascend 950](#ascend950) |
| 验证数据和缩放因子的跨卡收发 | [纯通信与量化通信](#collective) |
| 按专家处理不同长度的 Token | [MoE](#moe) |
| 选择 SHMEM 或 HCCL | [可选通信后端](#backend) |
| 通过 PyTorch 调用 | [PyTorch 扩展](../../examples/torch_binding/README.md) |

通信方式列说明对应样例实际使用的路径。

<a id="atlas"></a>

## 1 Atlas A2 / A3 矩阵乘融合

| 算子样例 | 数据类型 | 硬件平台 | 通信方式 | Kernel |
| --- | --- | --- | --- | --- |
| [AllGather + MatMul](../../examples/allgather_matmul/README.md) | FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) |
| [AllGather + MatMul + Dequant](../../examples/allgather_matmul_dequant/README.md) | INT8 → FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/allgather_matmul_dequant.md) |
| [AllGather + MatMul + Dequant + Bias](../../examples/allgather_matmul_dequant_bias/README.md) | INT8 → FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/allgather_matmul_dequant_bias.md) |
| [AllGather + MatMul（RDMA 写）](../../examples/allgather_matmul_rdma/README.md) | FP16 | A2 / A3 | 本卡 MTE、跨卡 RDMA WRITE | [参数](api/dgemm/kernel/allgather_matmul_with_rdma_write.md) |
| [AllGather + MatMul（远端读）](../../examples/allgather_matmul_remote_read/README.md) | FP16 | A2 / A3 | MTE GET | [远端读](api/dgemm/kernel/allgather_matmul_with_remote_read.md) · [本卡优先](api/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.md) |
| [AllGather + MatMul（浅融合）](../../examples/allgather_matmul_shallow_fusion/README.md) | FP16 | A2 | MTE GET | [参数](api/dgemm/kernel/allgather_matmul_shallow_fusion.md) |
| [AllGather + MatMul（W4A4）](../../examples/allgather_matmul_w4a4/README.md) | INT4 → BF16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/allgather_matmul_w4a4.md) |
| [AllGather + MatMul（保留聚集结果）](../../examples/allgather_matmul_with_gather_result/README.md) | FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/allgather_matmul_with_gather_result.md) |
| [MatMul + AllReduce](../../examples/matmul_allreduce/README.md) | FP16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/matmul_allreduce.md) |
| [MatMul + AllReduce（浅融合）](../../examples/matmul_allreduce_shallow_fusion/README.md) | FP16 | A2 | MTE GET | [参数](api/dgemm/kernel/matmul_allreduce_shallow_fusion.md) |
| [MatMul + Dequant + ReduceScatter Write](../../examples/matmul_dequant_reduce_scatter_write/README.md) | INT8 → FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/matmul_dequant_reduce_scatter_write.md) |
| [MatMul + ReduceScatter](../../examples/matmul_reduce_scatter/README.md) | FP16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/matmul_reduce_scatter.md) |
| [MatMul + ReduceScatter（浅融合）](../../examples/matmul_reduce_scatter_shallow_fusion/README.md) | FP16 | A2 | MTE GET | [参数](api/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md) |

<a id="ascend950"></a>

## 2 Ascend 950 矩阵乘融合

| 算子样例 | 数据类型 | 硬件平台 | 通信方式 | Kernel |
| --- | --- | --- | --- | --- |
| [AllGather + MatMul](../../examples/ascend950_allgather_matmul/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/ascend950_allgather_matmul.md) |
| [AllGather + MatMul（UDMA）](../../examples/ascend950_allgather_matmul_udma/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | 本卡 MTE，跨卡 UDMA PUT | [参数](api/dgemm/kernel/ascend950_allgather_matmul_with_udma.md) |
| [AllToAll + MatMul](../../examples/ascend950_alltoall_matmul/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/ascend950_alltoall_matmul.md) |
| [AllToAll + MatMul（分窗融合）](../../examples/ascend950_alltoall_matmul_fused/README.md) | MXFP8 / BF16 → BF16 | Ascend 950PR&950DT 系列产品 | 本卡直读，组内 UDMA，跨组 RDMA | [参数](api/dgemm/kernel/ascend950_alltoall_matmul_fused.md) · [全卡同步](api/comm/kernel/ascend950_hierarchical_barrier.md) |
| [MXFP4 AllGather + MatMul](../../examples/ascend950_fp4_mx_allgather_matmul/README.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/mx_allgather_matmul.md) |
| [MXFP4 MatMul + ReduceScatter](../../examples/ascend950_fp4_mx_matmul_reduce_scatter/README.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md) |
| [MXFP8 AllGather + MatMul](../../examples/ascend950_fp8_mx_allgather_matmul/README.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/mx_allgather_matmul.md) |
| [MatMul + AllToAll](../../examples/ascend950_matmul_alltoall/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/ascend950_matmul_alltoall.md) |
| [MatMul + ReduceScatter](../../examples/ascend950_matmul_reduce_scatter/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/matmul_reduce_scatter_tla.md) |
| [MatMul + ReduceScatter（UDMA）](../../examples/ascend950_matmul_reduce_scatter_udma/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | 本卡 MTE，跨卡 UDMA GET | [参数](api/dgemm/kernel/matmul_reduce_scatter_udma_tla.md) |
| [MXFP8 AllToAll + MatMul（Split K，URMA）](../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT 系列产品 | UDMA PUT | [分片](api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.md) · [本卡原子加](api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.md) |
| [MXFP8 MatMul + AllToAll（切 N 轴）](../../examples/ascend950_mxfp8_matmul_alltoall/README.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT 系列产品 | UDMA GET | [参数](api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md) |
| [MXFP8 MatMul + ReduceScatter](../../examples/ascend950_mxfp8_matmul_reduce_scatter/README.md) | MXFP8 E5M2 → BF16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md) |
| [QuantMatmul + AllToAll](../../examples/ascend950_quant_matmul_alltoall/README.md) | MXFP8 / MXFP4 / BF16 → BF16 | Ascend 950PR&950DT 系列产品 | 本卡直写，组内 UDMA，跨组 RDMA | [参数](api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) · [全卡同步](api/comm/kernel/ascend950_hierarchical_barrier.md) |

<a id="collective"></a>

## 3 纯通信与量化通信

| 算子样例 | 数据类型 | 硬件平台 | 通信方式 | Kernel |
| --- | --- | --- | --- | --- |
| [Hierarchical AllToAll](../../examples/ascend950_hierarchical_alltoall/README.md) | FP8 E4M3 + E8M0 | Ascend 950PR&950DT 系列产品 | 本卡 MTE，组内 UDMA，跨组 RDMA | [参数](api/comm/kernel/ascend950_hierarchical_alltoall.md) · [全卡同步](api/comm/kernel/ascend950_hierarchical_barrier.md) |
| [MX Quant + AllGather](../../examples/ascend950_mx_quant_allgather/README.md) | BF16 → MXFP8 / MXFP4 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/comm/kernel/mx_quant_allgather.md) |
| [Quant + AllGather](../../examples/ascend950_quant_allgather/README.md) | BF16 → HiF8 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/comm/kernel/quant_allgather.md) |
| [Quant + AllToAll](../../examples/ascend950_quant_alltoall/README.md) | BF16 → HiF8 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/comm/kernel/quant_alltoall.md) |

<a id="moe"></a>

## 4 MoE 与分组矩阵乘

### 4.1 Atlas A2 / Atlas A3

| 算子样例 | 数据类型 | 硬件平台 | 通信方式 | Kernel |
| --- | --- | --- | --- | --- |
| [AllToAllV + GMM v2](../../examples/alltoallv_gmm_v2/README.md) | FP16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/alltoallv_gmm_v2.md) |
| [AllToAllV + GroupedMatMul](../../examples/alltoallv_grouped_matmul/README.md) | FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/alltoallv_grouped_matmul.md) |
| [Dispatch + FFN + Combine](../../examples/dispatch_ffn_combine/README.md) | BF16 | A2 / A3 | MTE GET / PUT | [输入](api/dgemm/kernel/alltoallv_gmm_v2.md) · [输出](api/dgemm/kernel/gmm_alltoallv_v2.md) |
| [Dispatch + GMM](../../examples/dispatch_gmm/README.md) | FP16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/alltoallv_gmm_v2.md) |
| [Dispatch + GMM + Dequant + SwiGLU](../../examples/dispatch_gmm_dequant_swiglu/README.md) | BF16、INT8 → BF16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/alltoallv_gmm_dequant_v2.md) |
| [Dispatch + GMM + SwiGLU](../../examples/dispatch_gmm_swiglu/README.md) | BF16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/alltoallv_gmm_v2.md) |
| [GMM + AllToAllV v2](../../examples/gmm_alltoallv_v2/README.md) | FP16 | A2 / A3 | MTE PUT | [参数](api/dgemm/kernel/gmm_alltoallv_v2.md) |
| [GroupedMatMul + AllToAllV](../../examples/grouped_matmul_alltoallv/README.md) | FP16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/grouped_matmul_alltoallv.md) |
| [GroupedMatMul + AllToAllV（小 M）](../../examples/grouped_matmul_alltoallv_small_m/README.md) | FP16 | A2 | MTE PUT | [参数](api/dgemm/kernel/grouped_matmul_alltoallv_small_m.md) |
| [GroupedMatMul + AllToAllV（TLA）](../../examples/grouped_matmul_alltoallv_tla/README.md) | FP16 | A2 / A3 | MTE GET | [参数](api/dgemm/kernel/grouped_matmul_alltoallv_tla.md) |

### 4.2 Ascend 950PR&950DT 系列产品

| 算子样例 | 数据类型 | 硬件平台 | 通信方式 | Kernel |
| --- | --- | --- | --- | --- |
| [AllToAllV + GroupedMatMul](../../examples/ascend950_alltoallv_grouped_matmul/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/ascend950_alltoallv_grouped_matmul.md) |
| [Dispatch](../../examples/ascend950_dispatch/README.md) | BF16 → INT8 | Ascend 950PR&950DT 系列产品 | MTE PUT | [分阶段](api/comm/kernel/ascend950_dispatch.md) · [直发](api/comm/kernel/ascend950_dispatch_direct.md) |
| [Dispatch + FFN + Combine](../../examples/ascend950_dispatch_ffn_combine/README.md) | BF16 / MXFP8 E4M3 → BF16 | Ascend 950PR&950DT 系列产品 | MTE GET / PUT | [分发](api/dgemm/kernel/ascend950_alltoall_gmm.md) · [回传](api/dgemm/kernel/ascend950_gmm_alltoall.md) |
| [MXFP4 AllToAllV + GroupedMatMul](../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/mx_alltoallv_group_matmul.md) |
| [MXFP4 GroupedMatMul + AllToAllV](../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README.md) | MXFP4 E2M1 → FP16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/grouped_matmul_alltoallv_mx.md) |
| [MXFP8 AllToAllV + GroupedMatMul](../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT 系列产品 | MTE PUT | [参数](api/dgemm/kernel/mx_alltoallv_group_matmul.md) |
| [MXFP8 GroupedMatMul + AllToAllV](../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README.md) | MXFP8 E4M3 → FP16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/grouped_matmul_alltoallv_mx.md) |
| [GroupedMatMul + AllToAllV](../../examples/ascend950_grouped_matmul_alltoallv/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | MTE GET | [参数](api/dgemm/kernel/grouped_matmul_alltoallv_tla.md) |

<a id="backend"></a>

## 5 可选通信后端

[后端选择与启动方式](../../examples/allgather_matmul_optional_backend/README.md)

| 算子样例 | 数据类型 | 硬件平台 | 通信方式 | Kernel |
| --- | --- | --- | --- | --- |
| [AllGather + MatMul（HCCL 后端）](../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) | FP16 | A3 | HCCL 窗口 + MTE PUT | [参数](api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) |
| [AllGather + MatMul（SHMEM 后端）](../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README.md) | FP16 | A2 / A3 | SHMEM + MTE PUT | [参数](api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) |
| [AllGather + MatMul（HCCL）](../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | HCCL（CCU AllGather） | [参数](api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) |
| [AllGather + MatMul（SHMEM）](../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/README.md) | FP16 | Ascend 950PR&950DT 系列产品 | SHMEM + MTE PUT | [参数](api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) |

## 6 其他入口

[PyTorch 扩展](../../examples/torch_binding/README.md)介绍算子注册和 Python 调用。
