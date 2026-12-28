# 通信 Block

[English](../../../../en/api/comm/block/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/comm/block) · [CATCCOS API 列表](../../README.md) · [模板选择指南](../../../design/template_selection.md) · [算子样例](../../../operators.md)

确定每个核要访问的卡、数据块和通信方式，调度块内搬运。

## API 清单

### 调度与分块

| 组件名 | 描述 |
| --- | --- |
| [HierarchicalCommSwizzle](comm_block_hierarchical_swizzle.md) | 为各通信核分配对端、通信链路和数据块。 |
| [BlockCommSwizzle](comm_block_swizzle.md) | 将核号和轮次映射为对端卡号与数据块坐标。 |
| [BlockCommSchedulerAllToAllVAllGather](comm_block_scheduler_alltoallv_allgather.md) | AllToAllV Grouped MatMul 算子的 Block 层通信调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。 |
| [BlockCommSchedulerAllToAllVGmm](comm_block_scheduler_alltoallv_gmm.md) | 按各专家的 Token 数分配输入搬运任务。 |
| [BlockCommSchedulerDispatch](comm_block_scheduler_dispatch.md) | Dispatch 算子的 Block 层路由调度实现，适用于 Ascend 950PR&950DT 系列产品 平台。 |
| [BlockCommSchedulerGmmAllToAllV](comm_block_scheduler_gmm_alltoallv.md) | 按专家输出的实际长度分配回传任务。 |
| [BlockCommSchedulerReduceScatter](comm_block_scheduler_reduce_scatter.md) | 分配归约分散任务并计算输出偏移。 |
| [BlockCommSchedulerReduceScatterAllToAllV](comm_block_scheduler_reducescatter_alltoallv.md) | Grouped MatMul AllToAllV 算子的 Block 层通信调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。 |

### 块搬运

| 组件名 | 描述 |
| --- | --- |
| [通信调度策略](../comm_dispatch_policy.md) | 配置搬运方式、量化策略和 UB 缓冲级数。分层通信由调度器按对端选择链路。 |
| [CommBlock](comm_block.md) | 根据通信策略选择对应的搬运实现。 |
| [CommBlock （分层搬运）](comm_block_hierarchical_copy.md) | 根据链路选择 MTE 分块搬运或 UDMA、RDMA 多队列传输。 |
| [CommBlock （本地搬运）](comm_block_local_copy.md) | 通过 UB 分块搬运本卡数据。 |
| [CommBlock （RDMA 搬运）](comm_block_rdma_copy.md) | 调用 RDMA 搬运接口读写对端数据块。 |
| [CommBlock （远端分块搬运）](comm_block_remote_chunk_copy.md) | Dispatch GMM Dequant SwiGLU 算子的 Block 层数据拆分实现，适用于 Atlas A2 / Atlas A3 平台。 |
| [CommBlock （远端搬运）](comm_block_remote_copy.md) | 按 Tile 调度本卡与对端之间的数据搬运。 |
| [CommBlock (To Local Memory)](comm_block_to_local_mem.md) | 将共享区中的数据块读入本卡输出区。 |
| [CommBlock (To Shared Memory)](comm_block_to_share_mem.md) | 将本卡数据块写到共享区的指定位置。 |

### 量化与路由

| 组件名 | 描述 |
| --- | --- |
| [BlockEpilogue （按列反量化）](block_per_tensor_dequant.md) | 沿 N 维读取缩放因子，同列元素使用同一因子。 |
| [BlockQuantizeBf16Fp8 / BlockQuantizeBf16Int8](block_quantize.md) | Dispatch 算子的 Block 层行量化实现，适用于 Ascend 950PR&950DT 系列产品 平台。 |
| [CommBlockDispatch](comm_block_dispatch.md) | Dispatch 算子的 Block 层 Token 分发实现，适用于 Ascend 950PR&950DT 系列产品 平台。 |
| [CommBlockMxQuant](comm_block_mx_quant.md) | 按 MX 分组量化数据并生成缩放因子。 |

## API 拆解

### 从核号到通信块

`Catccos::Comm::Block` 中的调度器决定当前核搬哪一块，`CommBlock` 负责实际搬运。不同调度器的任务编号含义不同。

| 核心成员 | 功能 |
| --- | --- |
| [`BlockCommSwizzle::UpdateProblem()`](comm_block_swizzle.md#接口索引) | AllGather 每轮传入 `[有效行数, 列数, 卡数]`，更新本轮网格。最后一轮按剩余行数重新分块。 |
| [`BlockCommSwizzle::GetBlockCoord()`](comm_block_swizzle.md#接口索引) | 输入所有通信核共享的任务编号，返回 `[行块号, 列块号, 目标卡号]`。各核以 [`GetRealCore()`](comm_block_swizzle.md#接口索引) 为步长领取任务。 |
| [`HierarchicalCommSwizzle::IsActiveCore()`](comm_block_hierarchical_swizzle.md#接口说明) | 分层 AllToAll 以 AIV 核号指定对端。先跳过空闲核，再用 [`GetPeer()`](comm_block_hierarchical_swizzle.md#接口说明) 取得对端卡号。 |
| [`HierarchicalCommSwizzle::GetCoreLoop()`](comm_block_hierarchical_swizzle.md#接口说明) | 返回本核在当前窗口要搬的块数。非空窗口内，MTE 沿行分块，UDMA 和 RDMA 各用一个块覆盖该对端的整段数据。 |
| [`CommBlock::operator()`](comm_block_hierarchical_copy.md#接口说明) | 分层特化接收源和目标视图、有效行列数、对端及链路。返回 `true` 表示已提交网络请求，复用缓冲区前仍需确认请求完成。 |

### 从 Token 数到收发位置

变长交换按各卡实际的 Token 数计算偏移。下表前两个调度器位于 `Catlass::Gemm::Block`，`CommBlockDispatch` 位于 `Catccos::Comm::Block`。

| 核心成员 | 功能 |
| --- | --- |
| [`BlockCommSchedulerAllToAllVGmm::GetRemapperDst()`](comm_block_scheduler_alltoallv_gmm.md#接口说明) | 先交换再计算。把来源卡和本地专家对应的块映射到矩阵乘输入的起始行。 |
| [`BlockCommSchedulerGmmAllToAllV::GetRemapperSrc()`](comm_block_scheduler_gmm_alltoallv.md#接口说明) | 先计算再交换。根据专家的累计行数定位矩阵乘输出中要发回的分片。 |
| [`CommBlockDispatch::InitRouting()`](comm_block_dispatch.md#接口说明) | 输入各目标的发送行数和接收前缀和，生成收发偏移与目标卡访问顺序，供[先暂存再发送](comm_block_dispatch.md#接口说明)或[直接发送](comm_block_dispatch.md#接口说明)使用。 |

## 模板选择指南

先确认数据在哪张卡，再将对应的[通信策略](../comm_dispatch_policy.md)传给 `CommBlock` 的第一个模板参数。

- **只搬本卡数据**。用 [`AtlasCommLocalCopy`](../comm_dispatch_policy.md#接口索引) 选择[本卡搬运](comm_block_local_copy.md)。
- **所有对端走同一种链路**。MTE 和 UDMA 分别使用 `AtlasCommRemoteCopy` 和 `AtlasCommUdmaRemoteCopy` 的[远端搬运特化](comm_block_remote_copy.md)。Atlas A2 的 RDMA 路径使用 [`AtlasA2CommRdmaCopy`](comm_block_rdma_copy.md)。
- **不同对端走不同链路**。先由 [HierarchicalCommSwizzle](comm_block_hierarchical_swizzle.md#接口说明) 返回链路，再把它传给 [`AtlasCommHierarchicalCopy` 对应的搬运块](comm_block_hierarchical_copy.md#接口说明)。
