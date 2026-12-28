# 通信后端与跨卡同步

[English](../../../en/api/arch/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../include/catccos/arch) · [CATCCOS API 列表](../README.md) · [算子样例](../../operators.md)

使用 SHMEM、HCCL 或 HCOMM 后端，获取通信区地址并处理跨卡同步。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [Ascend950HcommComm](ascend950_hcomm_comm.md) | 初始化 HCOMM 并执行 FP16 AllGather。该封装的 CrossRankSync 为空函数。 |
| [CrossRankSync](cross_rank_sync.md) | 写入、检查和回收本卡或对端的同步标记。 |
| [HcclComm](hccl_comm.md) | 根据 MC² 配置访问通信区，提供卡号查询和跨卡同步。 |
| [ShmemComm](shmem_comm.md) | 从对称内存指针定位各卡地址，封装卡号查询和跨卡同步。 |

## API 拆解

### 通过通信后端访问数据

`Catccos::Arch` 下的三个后端使用不同的通信区。先根据 `Init` 所需的参数选择后端，再确认数据从哪里读、何时可以读。

| 核心成员 | 功能 |
| --- | --- |
| [`ShmemComm::Init`](shmem_comm.md#接口说明) · [`GetPeerMem`](shmem_comm.md#接口说明) | 传入本卡对称内存基址。指定卡号时，通过 `shmem_ptr` 取得对端对应地址。[`CrossRankSync()`](shmem_comm.md#接口说明) 调用 SHMEM 全卡屏障。 |
| [`HcclComm::Init`](hccl_comm.md#接口说明) · [`GetPeerMem`](hccl_comm.md#接口说明) | 传入 MC² 配置，记录各卡的通信窗口地址。指定卡号时返回该卡窗口。[`CrossRankSync()`](hccl_comm.md#接口说明) 在窗口尾部交换计数，等待各卡到齐。 |
| [`Ascend950HcommComm::AllGather`](ascend950_hcomm_comm.md#接口说明) | AIV 提交 FP16 聚集并等待完成，返回 `true` 后使用本卡接收区。该后端 [`GetPeerMem`](ascend950_hcomm_comm.md#接口说明) 始终返回本卡工作区，[`CrossRankSync()`](ascend950_hcomm_comm.md#接口说明) 为空实现。 |

### 直接交换跨卡标记

[`Catccos::Arch::CrossRankSync`](cross_rank_sync.md#接口索引) 是独立函数。负责本卡的 AIV 发布标记，负责其他来源的 AIV 分别检查本卡对应的接收槽。

| 核心成员 | 功能 |
| --- | --- |
| [`SetRankFlag`](cross_rank_sync.md#接口索引) · [`SetRemoteRankFlag`](cross_rank_sync.md#接口索引) | 先把标记写入本卡槽，再异步发送整个槽。发送值来自槽中的数据。 |
| [`FinalizeRemoteRankFlag`](cross_rank_sync.md#接口索引) | 等待发往指定对端的 RoCE 写请求完成。若同一个源槽发给多张卡，逐卡等待后才能覆盖它。 |
| [`CheckRankFlag`](cross_rank_sync.md#接口索引) · [`CheckRankOverFlag`](cross_rank_sync.md#接口索引) | 前者等本卡标记等于目标值，后者允许超过目标值。若要主动读取对端的标记，用 [`CheckRemoteRankFlag`](cross_rank_sync.md#接口索引)。 |
