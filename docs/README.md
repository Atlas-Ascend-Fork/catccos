# CATCCOS 项目文档

[English](README_en.md) · [代码仓](../README.md)

CATCCOS 把矩阵乘、量化等计算与多卡通信编排到同一套算子模板中。以 [AllGather + MatMul](zh/operators/implementation_patterns.md) 为例，保留 CATLASS 的矩阵乘组件，增加跨卡搬运、任务调度和同步。

## 1 开发实践

### 开发流程

- `01` [快速开始](zh/quickstart.md)　在两张卡上编译、运行并校验 MatMul + ReduceScatter。
- `02` [模板选择指南](zh/design/template_selection.md)　根据算子语义、芯片和通信方式选择 Kernel、Block 和 Tile。
- `03` [Host 组装与 Kernel 开发](zh/operators/implementation_patterns.md) · [组装代码](zh/operators/allgather_matmul.md)　从输入张量到算子启动，逐层选择模板。
- `04` [Kernel 流水与核间同步](zh/operators/implementation_patterns.md)　组织 AIC/AIV 流水和槽位同步。
- `05` [Tile 搬运](zh/api/comm/tile/tile_remote_copy.md)　选择读写方向和通信方式，传入源、目的张量及布局。
- `06` [后处理](zh/api/epilogue/block/README.md)　在矩阵乘后接入量化、反量化或激活函数。

### 调测与提交

- [提交前检查](zh/pre-commit-guide.md)　配置和执行代码检查。

## 2 算子样例

[算子清单](zh/operators.md)　按硬件平台、数据类型和通信方式选择样例。

| 样例 | 主要内容 |
| --- | --- |
| [AllGather + MatMul](../examples/allgather_matmul/README.md) | 聚集各卡输入 A，按来源卡依次写入矩阵乘结果。 |
| [QuantMatmul + AllToAll](../examples/ascend950_quant_matmul_alltoall/README.md) | 分轮计算，按列分发乘积，复用两个发送槽。 |
| [分层 AllToAll](../examples/ascend950_hierarchical_alltoall/README.md) | 按对端选择 MTE、UDMA、RDMA，分别传输数据和缩放因子。 |
| [Dispatch + FFN + Combine](../examples/ascend950_dispatch_ffn_combine/README.md) | 将 Token 路由到专家，计算后按原始位置合并结果。 |

## 3 通算融合设计

- `01` [分层设计](zh/design/README.md)　Host、Kernel、Block 和 Tile 的分工。
- `02` [通信方式与分组](zh/design/transport.md)　选择搬运方向、链路和队列。
- `03` [Swizzle 策略](zh/design/swizzle.md)　按核号和任务号定位矩阵块及目标卡。
- `04` [双缓冲流水](zh/design/pipeline.md)　对照双卡矩阵图理解计算与通信如何重叠。
- `05` [同步机制](zh/design/synchronization.md)　判断何时可以读取结果或覆盖缓冲区。

## 4 C++ API

[CATCCOS API 列表](zh/api/README.md)　按组件分类查找模板、函数原型、参数和调用示例。

## 5 常见问题

[FAQ](zh/FAQ.md)　出现异常时，按第一个失败的阶段查找原因。
