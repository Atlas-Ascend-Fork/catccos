# 融合算子 Kernel

[English](../../../../en/api/dgemm/kernel/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/dgemm/kernel) · [CATCCOS API 列表](../../README.md) · [模板选择指南](../../../design/template_selection.md) · [算子样例](../../../operators.md)

按计算与通信的先后顺序，选择矩阵乘与集合通信的融合实现。

## API 清单

### AllGather + MatMul

| 组件名 | 描述 |
| --- | --- |
| [AllGather MatMul （基础）](allgather_matmul.md) | 适用于 Atlas A2 / Atlas A3。沿行聚集各卡的 A，每轮用已收齐的行块乘以本卡 B，将结果按来源卡号写入 C。 |
| [AllGather MatMul Dequant](allgather_matmul_dequant.md) | 适用于 Atlas A2 / Atlas A3。聚集各卡的 A，与本卡 B 相乘，按列应用反量化缩放因子后写入 D。 |
| [AllGather MatMul Dequant Bias](allgather_matmul_dequant_bias.md) | 适用于 Atlas A2 / Atlas A3。聚集各卡的 A，与本卡 B 相乘，结合偏置和反量化缩放因子得到 C。 |
| [AllGather MatMul （浅融合）](allgather_matmul_shallow_fusion.md) | 适用于 Atlas A2 / Atlas A3。通过对称内存聚集 A，结合本卡 B 计算 C。 |
| [AllGather MatMul W4A4](allgather_matmul_w4a4.md) | 适用于 Atlas A2 / Atlas A3。聚集各卡的低精度输入，完成 4 位矩阵乘，再结合逐列和逐 Token 的缩放因子将累加结果 C 反量化为 D。 |
| [AllGather MatMul （聚集输出）](allgather_matmul_with_gather_result.md) | 适用于 Atlas A2 / Atlas A3。沿行聚集 A 并与本卡 B 相乘，同时保留聚集后的 A，供后续算子复用。 |
| [AllGather MatMul (Gather Output and Local MatMul)](allgather_matmul_with_gather_result_and_local_mm.md) | 适用于 Atlas A2 / Atlas A3。优先计算本卡行块，同时保留聚集后的 A 和矩阵乘结果。 |
| [AllGather MatMul （本地矩阵乘优先）](allgather_matmul_with_local_mm_opt.md) | 适用于 Atlas A2 / Atlas A3。先用本卡 A 和 B 计算本地行块，同时聚集其他卡的 A，再计算远端行块并写入 C。 |
| [AllGather MatMul （可选通信后端）](allgather_matmul_with_local_optional_backend.md) | 适用于 Atlas A2 / Atlas A3。通过所选通信后端聚集 A，先计算本卡行块，再将其他来源的乘积写入 C。 |
| [AllGather MatMul （RDMA 写）](allgather_matmul_with_rdma_write.md) | 适用于 Atlas A2 / Atlas A3。先把本卡 A 的当前行块拷入本地对称区，再用 RDMA 写入其他卡。 |
| [AllGather MatMul (Remote Read)](allgather_matmul_with_remote_read.md) | 适用于 Atlas A2 / Atlas A3。本卡先将 A 暂存到对称区，再主动读取各来源卡的数据，聚集后与本卡 B 相乘。 |
| [AllGather MatMul （远端读取与本地矩阵乘）](allgather_matmul_with_remote_read_local_mm_opt.md) | 适用于 Atlas A2 / Atlas A3。直接计算本卡贡献的行块，同时从其他卡读取 A，按来源卡号填充 C 的其余行块。 |
| [AllGather MatMul （MTE）](ascend950_allgather_matmul.md) | 适用于 Ascend 950PR&950DT 系列产品。各卡通过 MTE 聚集 A 的行块，使用本卡 B 计算并按来源卡号拼接 C。 |
| [AllGather MatMul （可选通信后端）](ascend950_allgather_matmul_with_local_optional_backend.md) | 适用于 Ascend 950PR&950DT 系列产品。可在 SHMEM 和 HCOMM 后端之间选择聚集实现。 |
| [AllGather MatMul （UDMA）](ascend950_allgather_matmul_with_udma.md) | 适用于 Ascend 950PR&950DT 系列产品。本卡 A 通过本地拷贝进入对称区，同时用 UDMA 写入其余卡，聚集后与本卡 B 相乘。 |
| [MX AllGather MatMul](mx_allgather_matmul.md) | 适用于 Ascend 950PR&950DT 系列产品。同时聚集 A 和对应的 MX 缩放因子，用本卡的 B 和 B 的缩放因子做矩阵乘，按来源卡号写入 C。 |

### AllToAll 与矩阵乘

| 组件名 | 描述 |
| --- | --- |
| [AllToAll MatMul （FP16）](ascend950_alltoall_matmul.md) | 适用于 Ascend 950PR&950DT 系列产品。按行分发 A，用各来源的分片完成矩阵乘。 |
| [AllToAll MatMul （BF16 / MXFP8）](ascend950_alltoall_matmul_fused.md) | 适用于 Ascend 950PR&950DT 系列产品。分窗交换输入，按各来源的 K 分片累加乘积。 |
| [MXFP8 AllToAll MatMul Split K](ascend950_alltoall_matmul_split_k_urma.md) | 适用于 Ascend 950PR&950DT 系列产品。先算本卡分片，再在 L0C 中累加远端分片的乘积。 |
| [MXFP8 AllToAll MatMul Split K (Local Atomic Add)](ascend950_alltoall_matmul_split_k_urma_local_atomic.md) | 适用于 Ascend 950PR&950DT 系列产品。先写入本卡分片的乘积，再用 FP16 原子加累加其他来源的乘积。 |
| [MatMul AllToAll](ascend950_matmul_alltoall.md) | 适用于 Ascend 950PR&950DT 系列产品。计算本卡 A 与 B 的乘积，沿 M 轴均分给各目标卡。 |
| [MXFP8 MatMul AllToAll (Slice M)](ascend950_matmul_alltoall_mx_slice_m.md) | 适用于 Ascend 950PR&950DT 系列产品。沿 M 维均分乘积，接收端按来源卡拼接行块。 |
| [MXFP8 MatMul AllToAll (Slice N)](ascend950_matmul_alltoall_mx_slice_n.md) | 适用于 Ascend 950PR&950DT 系列产品。沿 N 维均分乘积，本卡列块由 AIC 直接写入输出。 |
| [QuantMatmul AllToAll](ascend950_quant_matmul_alltoall.md) | 适用于 Ascend 950PR&950DT 系列产品。对 MX 或 BF16 输入做矩阵乘，按列分发结果，按来源卡沿行拼接。 |

### 分组矩阵乘与专家路由

| 组件名 | 描述 |
| --- | --- |
| [AllToAllV GMM Dequant](alltoallv_gmm_dequant_v2.md) | 适用于 Atlas A2 / Atlas A3。按每个专家的 Token 数从各卡收集输入，分组执行矩阵乘并反量化，供后续激活计算使用。 |
| [AllToAllV GMM](alltoallv_gmm_v2.md) | 适用于 Atlas A2 / Atlas A3。按各卡发给本地专家的 Token 数收集输入，按专家分组与本卡权重相乘。 |
| [AllToAllV Grouped MatMul](alltoallv_grouped_matmul.md) | 适用于 Atlas A2 / Atlas A3。按专家路由变长收集各卡的 Token，再执行本地分组矩阵乘。 |
| [AllToAll GMM](ascend950_alltoall_gmm.md) | 适用于 Ascend 950PR&950DT 系列产品。为 MoE 上投影读取各来源的 MXFP8 Token 和缩放因子，按本地专家重排并分组计算。 |
| [AllToAllV Grouped MatMul](ascend950_alltoallv_grouped_matmul.md) | 适用于 Ascend 950PR&950DT 系列产品。按专家路由接收各卡的 Token，等待当前块就绪后执行本地分组矩阵乘，按专家和来源卡写入 C。 |
| [GMM AllToAll](ascend950_gmm_alltoall.md) | 适用于 Ascend 950PR&950DT 系列产品。对各专家的 SwiGLU 量化结果做分组矩阵乘，将下投影结果发回来源卡。 |
| [GMM AllToAllV](gmm_alltoallv_v2.md) | 适用于 Atlas A2 / Atlas A3。按本地专家计算分组矩阵乘，再将各组结果按不同 Token 数发回目标卡。 |
| [Grouped MatMul AllToAllV](grouped_matmul_alltoallv.md) | 适用于 Atlas A2 / Atlas A3。按本地专家执行分组矩阵乘，再根据各卡的 Token 数回传结果，在 C 中按全局专家编号排列。 |
| [MX Grouped MatMul AllToAllV](grouped_matmul_alltoallv_mx.md) | 适用于 Ascend 950PR&950DT 系列产品。按本地专家使用 MX 输入和对应的缩放因子完成分组矩阵乘，再根据 Token 分布回传结果。 |
| [Grouped MatMul AllToAllV (Small M)](grouped_matmul_alltoallv_small_m.md) | 适用于 Atlas A2 / Atlas A3。面向每个专家接收行数较少的场景。 |
| [Grouped MatMul AllToAllV (TLA)](grouped_matmul_alltoallv_tla.md) | 适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品。按专家计算各分组乘积。 |
| [MX AllToAllV Grouped MatMul](mx_alltoallv_group_matmul.md) | 适用于 Ascend 950PR&950DT 系列产品。按专家的 Token 分布交换量化输入及其 MX 缩放因子，再用本卡专家权重执行分组矩阵乘。 |

### MatMul + AllReduce / ReduceScatter

| 组件名 | 描述 |
| --- | --- |
| [MatMul AllReduce](matmul_allreduce.md) | 适用于 Atlas A2 / Atlas A3。先计算本卡乘积，通过 ReduceScatter 完成分片归约，再用 AllGather 得到每张卡的完整结果 D。 |
| [MatMul AllReduce （浅融合）](matmul_allreduce_shallow_fusion.md) | 适用于 Atlas A2 / Atlas A3。矩阵乘生成本卡局部结果，通信侧根据就绪标记执行全归约。 |
| [MatMul Dequant ReduceScatter Write](matmul_dequant_reduce_scatter_write.md) | 适用于 Atlas A2 / Atlas A3。计算本地乘积，对结果做反量化并将对应行块写往各目标卡，归约后每卡保留一个行分片。 |
| [MatMul ReduceScatter](matmul_reduce_scatter.md) | 适用于 Atlas A2 / Atlas A3。计算本卡乘积，将各卡的局部结果按行分片归约。 |
| [MX MatMul ReduceScatter](matmul_reduce_scatter_mx_tla.md) | 适用于 Ascend 950PR&950DT 系列产品。按 MX 分组缩放因子计算局部乘积，沿行切分并归约各来源的结果，每卡仅保留本卡分片。 |
| [MatMul ReduceScatter （浅融合）](matmul_reduce_scatter_shallow_fusion.md) | 适用于 Atlas A2 / Atlas A3。按行划分归约目标卡，按 N 方向块的就绪进度归约各卡的局部乘积。 |
| [MatMul ReduceScatter (TLA)](matmul_reduce_scatter_tla.md) | 适用于 Ascend 950PR&950DT 系列产品。通过 TLA 布局和调度器定位局部乘积块，按目标卡划分行块，将各来源的部分和归约到 D。 |
| [MatMul ReduceScatter （UDMA）](matmul_reduce_scatter_udma_tla.md) | 适用于 Ascend 950PR&950DT 系列产品。计算局部乘积，将本卡拷贝和远端 UDMA 搬运分开调度，归约后仅保留本卡的行分片。 |

## API 拆解

命名空间为 `Catccos::DGemm::Kernel`。以 [`QuantMatmulAllToAll`](ascend950_quant_matmul_alltoall.md) 为例，Host 准备矩阵和对称内存，AIC 计算乘积，AIV 发送其他卡需要的列块。各 Kernel 的模板参数和启动方式见对应详情页。

| 核心成员 | 功能 |
| --- | --- |
| [`BlockMmad_`、`BlockMmadScheduler_`](ascend950_quant_matmul_alltoall.md#模板参数) | 调度器为每个 AIC 分配矩阵块，计算块根据输入类型和布局执行矩阵乘加。 |
| [`BlockComm_`、`CommScheduler_`](ascend950_quant_matmul_alltoall.md#模板参数) | 调度器为每个活跃的 AIV 指定目标卡和链路，通信块按指定链路搬运数据。 |
| [`IsQuantized_`](ascend950_quant_matmul_alltoall.md#模板参数) | 设为 `true` 时读入 MX 数据及其缩放因子，设为 `false` 时使用 BF16 输入。 |
| [`Arguments`](ascend950_quant_matmul_alltoall.md#kernel-参数) | Host 传入矩阵形状、卡号、通信分组、分轮配置和数据地址。 |
| [`GetWorkspaceSize()`](ascend950_quant_matmul_alltoall.md#约束说明) | 查询独立工作区字节数。本例返回 0，发送槽、输出和完成标记均需在对称区另行预留。 |
| [`ToUnderlyingArguments()`、`Params`](ascend950_quant_matmul_alltoall.md#kernel-参数) | 把 `Arguments` 转成设备使用的 `Params`，计算每轮行数和各缓冲区的地址。 |
| [`operator()<AscendC::AIC>`](ascend950_quant_matmul_alltoall.md#类模板概述) | 将本卡分片直接写入 Y，将其他卡需要的分片写入当前发送槽。 |
| [`operator()<AscendC::AIV>`](ascend950_quant_matmul_alltoall.md#类模板概述) | 等对应列块算完后发送。确认发送槽可复用时通知 AIC，最后汇总各来源的完成标记。 |

同样是矩阵乘和通信，数据流向决定了等待顺序。[AllGather + MatMul](allgather_matmul_with_local_mm_opt.md) 先算本卡的行块，收到其他卡的输入后再算对应行块。上例的 AIV 则要先等 AIC 算出目标卡所需的列块，才能发送。

## 模板选择指南

以 AllGather + MatMul 为例，先看后续算子需要哪些结果，再选同一平台的实现。

- **只需要乘积 C**。Atlas A2 / Atlas A3 可选[本卡优先](allgather_matmul_with_local_mm_opt.md)，用本卡 A 开始计算，同时接收其他行块。
- **后续还要用完整的 A**。Atlas A2 / Atlas A3 可选[保留聚集结果](allgather_matmul_with_gather_result_and_local_mm.md)，Host 要为 A 和 C 分别准备输出区。
- **在 Ascend 950PR&950DT 系列产品上聚集 A**。按可用链路选 [MTE](ascend950_allgather_matmul.md) 或 [UDMA](ascend950_allgather_matmul_with_udma.md)。输入带 MX 缩放因子时，选[同时聚集数据和缩放因子](mx_allgather_matmul.md)的实现。
