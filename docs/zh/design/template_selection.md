# 模板选择指南

[English](../../en/design/template_selection.md)

[文档首页](../../README.md) · [CATCCOS API 列表](../api/README.md) · [算子清单](../operators.md)

先确定每张卡需要的输出，再选 Kernel。用[算子清单](../operators.md)核对芯片、数据类型和通信方式，打开对应样例的 `*_device.h` 查看模板组合。

## 1 按输入和输出选 Kernel

先按输出布局找到算子，再核对模板适用的芯片。Atlas A2 / Atlas A3 指 Atlas A2 系列产品和 Atlas A3 系列产品，Ascend 950PR&950DT 系列产品按该产品系列的名称表述。`RankSize` 是参与通信的总卡数。在先计算后分发的示例中，`[M, N]` 是每卡乘积的形状，K 是矩阵乘的公共维度。

| 每张卡要得到什么 | 推荐 Kernel | 选择依据 |
| --- | --- | --- |
| 用所有卡的 A 和本卡 B 做矩阵乘 | AllGather + MatMul（[Atlas A2 / Atlas A3](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) · [Ascend 950PR&950DT 系列产品](../api/dgemm/kernel/ascend950_allgather_matmul.md)） | 沿行聚集 A。Ascend 950PR&950DT 系列产品若还要聚集 MX 缩放因子，选 [MX AllGather + MatMul](../api/dgemm/kernel/mx_allgather_matmul.md)。 |
| 交换输入后，沿 K 维累加各卡的乘积 | [AllToAll + MatMul，Split K](../api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.md)（Ascend 950PR&950DT 系列产品） | 先算本地 K 分片，收到其余分片后继续累加。 |
| 先做矩阵乘，从每卡取连续的**若干行** | [MatMul + AllToAll](../api/dgemm/kernel/ascend950_matmul_alltoall.md)（Ascend 950PR&950DT 系列产品） | 每个来源提供 `M / RankSize` 行、全部 N 列。按来源卡拼接，输出 `[M, N]`。 |
| 先做矩阵乘，从每卡取连续的**若干列** | [QuantMatmul + AllToAll](../api/dgemm/kernel/ascend950_quant_matmul_alltoall.md)（Ascend 950PR&950DT 系列产品） | 每个来源提供全部 M 行、`N / RankSize` 列。按来源卡拼接，输出 `[M × RankSize, N / RankSize]`。 |
| 各卡乘积相加，每卡保留和的一部分 | MatMul + ReduceScatter（[Atlas A2 / Atlas A3](../api/dgemm/kernel/matmul_reduce_scatter.md) · [Ascend 950PR&950DT 系列产品](../api/dgemm/kernel/matmul_reduce_scatter_tla.md)） | 相同位置的元素需要相加。Atlas A2 / Atlas A3若每卡都要完整结果，可选 [MatMul + AllReduce](../api/dgemm/kernel/matmul_allreduce.md)。 |
| 按专家收集数量不同的 Token 再计算 | AllToAllV + Grouped MatMul（[Atlas A2 / Atlas A3](../api/dgemm/kernel/alltoallv_grouped_matmul.md) · [Ascend 950PR&950DT 系列产品](../api/dgemm/kernel/ascend950_alltoallv_grouped_matmul.md)） | 用专家计数表决定各段起点和长度。先算后发可选 [Grouped MatMul + AllToAllV](../api/dgemm/kernel/grouped_matmul_alltoallv_tla.md)。 |
| 只交换矩阵和缩放因子 | [分层 AllToAll](../api/comm/kernel/ascend950_hierarchical_alltoall.md)（Ascend 950PR&950DT 系列产品） | 数据和 Scale 分别配置布局与搬运块，共用通信调度器。 |

同一算子有多个实现时，可参考 [AllGather + MatMul 的选型示例](../api/dgemm/kernel/README.md#模板选择指南)。

## 2 按任务选 Block 和 Tile

| 需要决定什么 | 推荐组件 |
| --- | --- |
| 计算核负责哪个输出块 | 聚集后计算用 [GemmBlockSwizzleAllGatherMesh](../api/dgemm/block/block_swizzle_allgather.md)。Split K 用 [K 分片调度器](../api/dgemm/block/block_swizzle_alltoall_matmul_k_split.md)安排 M、N 的遍历顺序，由[计算块](../api/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.md)把 K 分片映射到来源卡。 |
| 通信核如何分工 | 规则矩阵按块分配用 [BlockCommSwizzle](../api/comm/block/comm_block_swizzle.md)。按目标卡选择链路用 [HierarchicalCommSwizzle](../api/comm/block/comm_block_hierarchical_swizzle.md)。 |
| 一块数据如何在卡间搬运 | 固定用 MTE 或 UDMA 时选[远端搬运块](../api/comm/block/comm_block_remote_copy.md)，读写方向见 [TileRemoteCopy](../api/comm/tile/tile_remote_copy.md)。Atlas A2 的 RDMA 路径选 [RDMA 搬运块](../api/comm/block/comm_block_rdma_copy.md)。按对端切换链路时选[分层搬运块](../api/comm/block/comm_block_hierarchical_copy.md)。 |
| 等多少数据到达才能继续 | 按来源卡或全部来源等待用 [TileHierarchicalReady](../api/comm/tile/tile_hierarchical_ready.md)。按处理进度等待用 [TilePeerProgress](../api/comm/tile/tile_peer_progress.md)。所有卡都要到达同一阶段时查看 [HierarchicalBarrier](../api/comm/kernel/ascend950_hierarchical_barrier.md)。 |
| 输出是否还要转换精度或做激活 | 从[后处理 Block](../api/epilogue/block/README.md)选择量化、反量化或 SwiGLU。 |

按具体实现查找　[计算块与预取](../api/dgemm/block/README.md#模板选择指南) · [通信策略与搬运块](../api/comm/block/README.md#模板选择指南) · [读写方向与等待范围](../api/comm/tile/README.md#模板选择指南)

## 3 双卡示例 · QuantMatmul + AllToAll

在 Ascend 950PR&950DT 系列产品上，两张卡各算出 `[769, 1024]` 的乘积。卡 0 取两个乘积的左 512 列，卡 1 取右 512 列，每张卡最终得到 `[1538, 512]`。各来源的数据分开存放，无需相加。

[设备配置](../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h)按以下顺序组合模板。

1. **选计算块。** MXFP8、MXFP4 选择 [`MmadMx` 策略](../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h#L58)，由 `PackedMxTileCopyTla` 搬运矩阵和缩放因子。BF16 用 `MmadPingpong`，不传 MX 缩放因子。
2. **选通信块。** 本卡列块由 AIC 直写输出。[`HierarchicalCommSwizzle`](../api/comm/block/comm_block_hierarchical_swizzle.md) 为每个活跃 AIV 指定目标卡，对其他卡按分组选择 UDMA 或 RDMA。[`CommBlock`](../api/comm/block/comm_block_hierarchical_copy.md#commblock) 按传入的链路发送对应列块。组内的卡必须确实支持 UDMA 互连，见[通信方式与分组](transport.md)。
3. **选同步点。** [复用发送槽前](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L695)，UDMA 逐队列等待，RDMA 由搬运块等待。本卡 AIV 会合后通知 AIC 可以覆盖旧槽。最后由 AIV 0 调用 [`WaitAll`](../api/comm/tile/tile_hierarchical_ready.md#waitall)，等本卡收齐各来源的完成标记。参见[双缓冲流水](pipeline.md)和[同步机制](synchronization.md)。

此例中 `RankSize = 2`，`N / RankSize = 512`，同时满足 MX 路径要求的 256 倍数和 BF16 路径要求的 128 倍数。[样例 README](../../../examples/ascend950_quant_matmul_alltoall/README.md)给出了完整约束和分轮示意图。

## 4 从模板到调用

- **模板参数**在编译时选择类型、布局、分块和通信策略。替换一个 Block 时，核对它的输入输出类型与上下游是否匹配。
- **Kernel 参数**在运行时给出形状、卡号、指针和工作区。实现同时提供 `Arguments` 与 `Params` 时，Host 构造 `Arguments`，再由 Kernel 的参数转换函数生成设备使用的 `Params`。

[DeviceDGemm](../api/dgemm/device/device_dgemm.md) 的 `GetWorkspaceSize` 只查询独立工作区。QuantMatmul + AllToAll 的[查询结果为 0](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L444)，Host 仍需用 [`SymLayout::TotalBytes`](../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L462) 计算对称区容量。准备好内存后，调用 [`Initialize` 和 `Run`](../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L330) 启动算子。
