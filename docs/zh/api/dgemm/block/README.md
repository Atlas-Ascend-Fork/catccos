# 矩阵乘 Block

[English](../../../../en/api/dgemm/block/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/dgemm/block) · [CATCCOS API 列表](../../README.md) · [模板选择指南](../../../design/template_selection.md) · [算子样例](../../../operators.md)

按矩阵形状或各专家的 Token 数分配计算块，选择矩阵乘策略，控制预取和结果写回。

## API 清单

### 分块与调度

| 组件名 | 描述 |
| --- | --- |
| [AllToAllVAllGatherProblemShape](../alltoallv_allgather_problem_shape.md) | 按卡号和专家编号查询本卡发往各专家的 Token 数，以及本地专家从各卡接收的 Token 数。 |
| [BlockMmadSchedulerAllToAllVAllGather](block_scheduler_alltoallv_allgather.md) | AllToAllV Grouped MatMul 算子的 Block 层计算调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。 |
| [BlockMmadSchedulerReduceScatterAllToAllV](block_scheduler_reducescatter_alltoallv.md) | Grouped MatMul AllToAllV 算子的 Block 层计算调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。 |
| [GemmBlockSwizzleAllGatherMesh](block_swizzle_allgather.md) | 将计算任务映射到来源卡和矩阵块坐标。 |
| [GemmBlockSwizzleAllToAllMatmulKSplit](block_swizzle_alltoall_matmul_k_split.md) | MXFP8 AllToAll MatMul Split K 算子的 Block 层计算分块实现，适用于 Ascend 950PR&950DT 系列产品 平台。 |

### 矩阵乘加

| 组件名 | 描述 |
| --- | --- |
| [MmadAtlasA2PingpongOptionalBias](../dispatch_policy.md) | 为支持可选偏置的矩阵乘选择双缓冲实现。 |
| [BlockMmadMxAllToAllMatmulKSplit / BlockMmadBf16AllToAllMatmulKSplit](block_mmad_mx_alltoall_matmul_k_split.md) | 在 Ascend 950PR&950DT 系列产品上按来源卡累加 MX 或 BF16 的 K 分片。 |
| [BiasFixpipeBlockMmad](block_mmad_pingpong_bias_fixpipe.md) | 执行带偏置的双缓冲矩阵乘并写回结果。 |
| [BlockMmad (Optional Bias)](block_mmad_pingpong_optional_bias.md) | MatMul Dequant ReduceScatter Write 算子的 Block 层可选偏置乘加实现，适用于 Atlas A2 / Atlas A3 平台。 |
| [FixpipeBlockMmad (Async Writeback)](block_mmad_preload_async_fixpipe.md) | Dispatch GMM Dequant SwiGLU 算子的 Block 层预取和异步写回实现，适用于 Atlas A2 / Atlas A3 平台。 |
| [FixpipeBlockMmad (Preload)](block_mmad_preload_fixpipe.md) | 在矩阵乘期间预取下一块数据，通过 Fixpipe 写回结果。 |
| [BlockMmadTlaDynamic](block_mmad_preload_tla_dynamic.md) | 根据实际块形状预取下一块矩阵并执行乘加。 |

### 数据搬运

| 组件名 | 描述 |
| --- | --- |
| [CopyGmToL1](copy_gm_to_l1.md) | 将一维向量按 32 字节对齐后从 GM 搬到 L1。 |
| [CatccosCopyL0CToGm](copy_l0c_to_gm.md) | 在 Atlas A2 上按通道反量化，将 L0C 的结果写回行主序 GM。 |

## API 拆解

下列 AllGather 调度器和 Split K 计算块位于 `Catccos::DGemm::Block`。Kernel 先为当前核找到任务，再按实际块大小读取 A、B 并写回结果。

### 定位计算块

| 核心成员 | 功能 |
| --- | --- |
| [`GetCoreLoops()`](block_swizzle_allgather.md#接口索引) | AllGather 调度器返回当前问题的任务总数。各核从自己的任务号开始，按参与核数递增。 |
| [`GetBlockCoord()`](block_swizzle_allgather.md#接口索引)、[`GetBlockOffset()`](block_swizzle_allgather.md#接口索引) | 两者都接收线性任务号。前者返回块坐标与来源卡，后者返回块在矩阵中的起始位置。 |
| [`GetActualBlockShape()`](block_swizzle_allgather.md#接口索引) | 输入块坐标，返回矩阵边界内的实际大小，供尾块计算使用。 |
| [`UpdateCommContext()`](block_scheduler_alltoallv_allgather.md#接口说明)、[`UpdateMmadContext()`](block_scheduler_alltoallv_allgather.md#接口说明) | AllToAllV Grouped MatMul 先按轮次更新可用的 Token 范围，再按本地专家和来源卡确定本次矩阵乘的行区间。 |

### 执行乘加与搬运

| 核心成员 | 功能 |
| --- | --- |
| [`SourceRank()`](block_mmad_mx_alltoall_matmul_k_split.md#接口说明)、[`SourceKOffset()`](block_mmad_mx_alltoall_matmul_k_split.md#接口说明) | Split K 计算根据来源顺序找到分片所属的卡，把逻辑 K 坐标换算到完整 K 维的对应位置。 |
| [`FixpipeBlockMmad::operator()`](block_mmad_preload_async_fixpipe.md#接口说明)、[`SynchronizeBlock()`](block_mmad_preload_async_fixpipe.md#接口说明) | 异步写回版本把 K 分片加入预取队列。最后处理本核队列中剩余的乘加任务并发起写回。 |
| [`Catlass::Gemm::Block::BlockMmad`](block_mmad_pingpong_optional_bias.md#接口说明) | 可选偏置特化接收 A、B、C、偏置和实际块大小。偏置地址非空时，在初始化累加器时按列加偏置。 |
| [`CopyGmToL1`](copy_gm_to_l1.md#接口说明)、[`CatccosCopyL0CToGm`](copy_l0c_to_gm.md#接口说明) | 均位于 `Catlass::Gemm::Tile`。前者把一维向量读入 L1，后者用逐通道缩放因子把累加结果反量化后写回 GM。 |

## 模板选择指南

- **预取下一块**。分块形状由模板确定时，选 [FixpipeBlockMmad](block_mmad_preload_fixpipe.md)。运行时传入 L1 分块形状并使用 TLA 张量时，选 [BlockMmadTlaDynamic](block_mmad_preload_tla_dynamic.md)。
- **处理偏置**。需要在乘加时叠加偏置、写回时按通道反量化时，查看 [BiasFixpipeBlockMmad](block_mmad_pingpong_bias_fixpipe.md)。MatMul Dequant ReduceScatter Write 的可选偏置路径使用 [BlockMmad 特化](block_mmad_pingpong_optional_bias.md)。
- **按来源卡累加 K 分片**。Ascend 950PR&950DT 系列产品 的 [Split K 计算块](block_mmad_mx_alltoall_matmul_k_split.md)按输入类型选择 MX 或 BF16 实现。
