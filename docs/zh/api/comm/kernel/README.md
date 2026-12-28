# 通信 Kernel

[English](../../../../en/api/comm/kernel/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/comm/kernel) · [CATCCOS API 列表](../../README.md) · [模板选择指南](../../../design/template_selection.md) · [算子样例](../../../operators.md)

执行分层 AllToAll、全卡同步、量化通信或 Token 分发。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [Dispatch](ascend950_dispatch.md) | 适用于 Ascend 950PR&950DT 系列产品。按目标卡暂存并分发量化后的 Token，样例在 `M ≥ 512` 时使用。 |
| [Dispatch Direct](ascend950_dispatch_direct.md) | 适用于 Ascend 950PR&950DT 系列产品。直接将量化后的 Token 写到目标位置，样例在 `M < 512` 时使用。 |
| [HierarchicalAllToAll](ascend950_hierarchical_alltoall.md) | 适用于 Ascend 950PR&950DT 系列产品。按目标卡选择 MTE、UDMA 或 RDMA，分别交换主数据及缩放因子。 |
| [HierarchicalBarrier](ascend950_hierarchical_barrier.md) | 适用于 Ascend 950PR&950DT 系列产品。用逐轮翻倍的通信距离在所有卡之间交换到达标记。 |
| [MX Quant AllGather](mx_quant_allgather.md) | 适用于 Ascend 950PR&950DT 系列产品。聚集各卡按 MX 分组量化的数据和缩放因子。 |
| [Quant AllGather](quant_allgather.md) | 适用于 Ascend 950PR&950DT 系列产品。用同一缩放因子量化本卡输入，再聚集各卡的结果。 |
| [Quant AllToAll](quant_alltoall.md) | 适用于 Ascend 950PR&950DT 系列产品。按目标卡切分并量化输入，再交换量化结果。 |

## API 拆解

通信 Kernel 位于 `Catccos::Comm::Kernel`。以 `HierarchicalAllToAll` 为例，Host 准备对称工作区并转换参数，设备侧按核类型分工。

| 核心成员 | 功能 |
| --- | --- |
| [`BlockComm_`、`BlockCommScale_`](ascend950_hierarchical_alltoall.md#模板参数) | 两个通信块分别搬运主数据和缩放因子，共用 `BlockCommScheduler_` 指定的调度策略。 |
| [`Arguments`](ascend950_hierarchical_alltoall.md#kernel-参数) | Host 传入每个对端的矩阵行列数、本卡编号、总卡数、数据和缩放因子的收发地址，以及队列数和轮次标记。 |
| [`GetWorkspaceSize()`](ascend950_hierarchical_alltoall.md#kernel-参数) | 根据总卡数返回通知区所需字节数。调用方在各卡申请相同大小的对称工作区，首次使用前清零。 |
| [`ToUnderlyingArguments()`](ascend950_hierarchical_alltoall.md#kernel-参数) | 将 `Arguments` 和工作区地址转换为设备参数 `Params`，同时算出主数据和缩放因子各自的对端分片步长。 |
| [`operator()<AscendC::AIV>`](ascend950_hierarchical_alltoall.md#类模板概述) | 每个活动核给一个对端发送主数据和缩放因子，再发布就绪标记。0 号 AIV 核汇总本卡收到的全部标记。 |
| [`operator()<AscendC::AIC>`](ascend950_hierarchical_alltoall.md#类模板概述) | 0 号 AIC 核等待本卡接收就绪。若还需要确认所有卡都已到达同一同步点，使用独立的 [`HierarchicalBarrier`](ascend950_hierarchical_barrier.md)。 |

[`MxQuantAllGather`](mx_quant_allgather.md)、[`QuantAllGather`](quant_allgather.md) 和 [`QuantAllToAll`](quant_alltoall.md) 由调用方直接构造 `Params`，通过 `operator()(Params&)` 执行。
