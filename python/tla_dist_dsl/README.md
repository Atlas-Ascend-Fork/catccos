# CATCCOS TLA Dist DSL

[English](README_en.md)

在 Ascend 950PR 和 950DT 上，用 `catlass.tla` 描述计算，用 `catccos.tla_dist` 描述跨 rank 通信。Host 侧通过 SHMEM Python 接口初始化通信并管理对称内存。

## 开发指南

| 任务 | 文档 |
| --- | --- |
| 安装依赖、编译 DSL、验证双卡精度 | [源码构建](../../docs/zh/dsl/build.md) · [快速上手](../../docs/zh/dsl/quickstart.md) |
| 选择通信接口 | [五个模块的 API 速查](../../docs/zh/dsl/api.md) · [同步与信号](../../docs/zh/dsl/synchronization.md) |
| 初始化 SHMEM、分配张量、启动 kernel | [Host 编程](../../docs/zh/dsl/host.md) |
| 验证数据搬运、信号和集合通信 | [多卡端到端测试](tests/end_to_end/README.md) |

## Python DSL API

[按模块查看 API 速查表](../../docs/zh/dsl/api.md)，或进入下列页面查看函数原型、参数和示例。

| 模块 | 功能 |
| --- | --- |
| [`amo`](../../docs/zh/dsl/amo.md) | FP32 数据累加和 Int32 信号更新 |
| [`collective`](../../docs/zh/dsl/collective.md) | team 或 WORLD 范围的集合同步 |
| [`direct`](../../docs/zh/dsl/direct.md) | 查询 PE、等待通信队列完成、收发信号 |
| [`mem`](../../docs/zh/dsl/mem.md) | 获取对端对称内存指针 |
| [`rma`](../../docs/zh/dsl/rma.md) | 单边读写、分块搬运和 SIMT 协作传输 |

## 融合算子样例

| 样例 | 主要内容 |
| --- | --- |
| [Matmul-ReduceScatter](examples/fusion_ops/matmul_reduce_scatter.py) | 各 rank 计算矩阵积，跨卡求和并按行分片。 |
| [QuantMatmul-AllToAll](../../docs/zh/dsl/quant_matmul_alltoall.md) | 按列分发 BF16 结果，验证单机 MTE、UDMA 或双机 UDMA + RDMA，测量有效带宽。 |
| [AllToAll-Matmul](../../docs/zh/dsl/alltoall_matmul.md) | 按行窗口交换 A 的分片，与本地 B 的对应行块相乘并累加，支持 BF16 和 MXFP8 输入。 |
| [MegaMoE](examples/mega_moe/README.md) | 验证 A8W4 路由专家和可选的卡内 A8W8 共享专家，覆盖 Decode 和 Prefill。 |
