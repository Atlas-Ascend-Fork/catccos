# 通信 Tile

[English](../../../../en/api/comm/tile/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/comm/tile) · [CATCCOS API 列表](../../README.md) · [模板选择指南](../../../design/template_selection.md) · [算子样例](../../../operators.md)

读写单个数据块，发送就绪标记或等待对端进度。

## API 清单

### 读写与类型转换

| 组件名 | 描述 |
| --- | --- |
| [CopyInt4GmToUbRowMajor / CopyInt4UbToGmRowMajor](copy_int4_rowmajor.md) | 按行在 GM 和 UB 之间搬运打包的 INT4 数据。 |
| [CopyUb2Gm](copy_ub_to_gm.md) | 将 UB 中的数据按目标布局写回 GM。 |
| [TileRemoteChunkCopy](tile_remote_chunk_copy.md) | Dispatch GMM Dequant SwiGLU 算子的 Tile 层双输出搬运实现，适用于 Atlas A2 / Atlas A3 平台。 |
| [TileRemoteCopy](tile_remote_copy.md) | 按指定链路执行跨卡读写。 |
| [TileRemoteCopyLocalUbToShmem](tile_remote_copy_local_ub_to_shmem.md) | 将本卡 UB 中的数据写入对端对称内存。 |
| [TileRemoteCopyShmemToLocalUb](tile_remote_copy_shmem_to_local_ub.md) | 从对端对称内存读取数据到本卡 UB。 |

### 进度与同步

| 组件名 | 描述 |
| --- | --- |
| [TileHierarchicalReady](tile_hierarchical_ready.md) | 发送完成通知，等待本卡接收的数据就绪。 |
| [TilePeerProgress](tile_peer_progress.md) | 按块数或轮次跟踪各卡的通信进度。 |

## API 拆解

### 搬运一个 Tile

通信 Tile 位于 `Catccos::Comm::Tile`。调用前先定位源和目标的起点，再按本次有效形状搬运，末块可以小于配置的 Tile。

| 核心成员 | 功能 |
| --- | --- |
| [`TileRemoteCopy::Params::TileShape()`](tile_remote_copy.md#接口索引) | 返回 `[Tile 行数, Tile 列数]`。动态模式读取运行参数，[静态模式](tile_remote_copy.md#接口索引)从模板类型获取。 |
| [`TileRemoteCopy::operator()`](tile_remote_copy.md#接口索引) | 传入目标和源张量及布局、有效行列数、UB 临时区、事件号和对端卡号。MTE 按有效行列搬运，当前 RDMA 和 UDMA 特化按源行步长连续传输，含行尾填充。 |
| [`TileRemoteChunkCopy::CopyGmToUbC`](tile_remote_chunk_copy.md#功能说明) | 双输出搬运先将打包的行读入 UB，再通过 `CopyUbToGmD0` 和 `CopyUbToGmD1` 分别写回数据矩阵和缩放向量。 |

### 判断数据何时可用

| 核心成员 | 功能 |
| --- | --- |
| [`TileHierarchicalReady::Notify()`](tile_hierarchical_ready.md#接口说明) | 给同一对端提交完本轮数据和缩放因子后发布轮次标记。标记写入对端为本卡保留的槽。 |
| [`TileHierarchicalReady::WaitAll()`](tile_hierarchical_ready.md#接口说明) | 本卡一个核等每个来源的标记都达到指定轮次，再更新本卡汇总槽。它只确认本卡收齐数据。 |
| [`TilePeerProgress::AddBlock()`](tile_peer_progress.md#接口说明) | 每个 Put 块写完后累加一次。接收方用 [`ExpectBlocks()`](tile_peer_progress.md#接口说明) 登记各来源本轮新增的块数。 |
| [`TilePeerProgress::FinishRound()`](tile_peer_progress.md#接口说明) | 对同一来源的整轮 Get 完成后只报告一次。数据提供方用 [`ExpectRound()`](tile_peer_progress.md#接口说明) 登记轮次。 |
| [`TilePeerProgress::WaitTotal()`](tile_peer_progress.md#接口说明) | 遍历完对端后，远端原子模式等本卡总计数达标。本地发布模式已逐卡等待，此处直接返回。 |

## 模板选择指南

- **从哪里读、写到哪里**。本卡发给对端用 [`Put`](tile_remote_copy.md#接口索引)，本卡主动取回用 [`Get`](tile_remote_copy.md#接口索引)。这两个示例使用 MTE，其他链路见 [TileRemoteCopy](tile_remote_copy.md)。
- **哪些来源到齐才能计算**。只依赖一张卡时用 [`WaitSource`](tile_hierarchical_ready.md#接口说明)。依赖所有来源时，由一个核调用 [`WaitAll`](tile_hierarchical_ready.md#接口说明)，其他本卡核可用 [`WaitReady`](tile_hierarchical_ready.md#接口说明) 等待汇总结果。
- **按块或轮次报告进度**。链路支持远端原子加时可用 `RemoteAtomic`。只允许本卡更新计数时用 `LocalPublish`，为每个对端预留一个槽。见 [TilePeerProgress](tile_peer_progress.md)。
