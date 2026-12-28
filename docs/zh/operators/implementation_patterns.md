# Host 组装与 Kernel 开发

[English](../../en/operators/implementation_patterns.md)

[文档首页](../../README.md) · [快速开始](../quickstart.md) · [算子清单](../operators.md)

以 Atlas A2 / A3 的 [AllGather + MatMul](../../../examples/allgather_matmul/README.md) 为例。每卡已有一个能处理 `A [M, K] × B [K, N]` 的矩阵乘。增加 AllGather 后，还需要接收其他卡的 A，并将来源卡 i 的结果写到 C 的第 `[i × M, (i + 1) × M)` 行。

## 1 Host 侧组装

| 阅读顺序 | 接口 | 功能 |
| --- | --- | --- |
| [main.cpp](../../../examples/allgather_matmul/main.cpp) | `CocTilingParams` | 设置矩阵形状、每轮分块数、卡号和总卡数。各进程绑定对应设备，初始化 SHMEM。 |
| [Host 实现](../../../examples/allgather_matmul/allgather_matmul_host.h) | `AllGatherMatmulOperator` | 从输入文件装载 A、B，分配 C，按 B 的布局判断是否需要额外工作区。 |
| [Device 配置](../../../examples/allgather_matmul/allgather_matmul_device.h) | `AllGatherMatmulConfig` | 组合计算类型、通信策略和调度器，确定 Kernel 类型。 |
| [启动器](../api/dgemm/device/device_dgemm.md) | `Initialize`、`Run` | 将 Host 的 `Arguments` 转成 `Params`，在指定流上下发 Kernel。 |

[CatccosOperator](../../../utils/catccos_operator.h) 约定参数检查、内存分配和结果写回接口。使用[注册表](../../../utils/operator_registry.h)的样例通过名称创建对象。

```cpp
// AllGather MatMul 的 Host 实现中注册，程序初始化时执行。
REGISTER_OPERATOR("AllGatherMatmul", AllGatherMatmulOperator);

// main.cpp 中按同名入口创建，后续分配 A、B 和输出 C。
auto op = OperatorRegistry::Instance().CreateOperator("AllGatherMatmul");
```

## 2 选择 Block 和 Tile

已有的 CATLASS 矩阵乘组件可以继续使用。融合时先确定通信的数据是 A 还是乘积，再确定每轮处理的区域。

| 组件 | 本例的选择 | 决定什么 |
| --- | --- | --- |
| `BlockMmad` | CATLASS 的矩阵乘块 | 一次乘加的类型、L1 和 L0 分块。 |
| [BlockMmadScheduler](../api/dgemm/block/block_swizzle_allgather.md) | `GemmBlockSwizzleAllGatherMesh` | 当前计算块来自哪张卡，在 C 的哪个位置。 |
| [BlockCommScheduler](../api/comm/block/comm_block_swizzle.md) | `BlockCommSwizzle` | 当前通信核访问哪张卡，处理 A 的哪几行。 |
| [BlockComm](../api/comm/block/comm_block_remote_copy.md) | `CommBlock` | 将一个通信块继续划成 Tile。 |
| [TileRemoteCopy](../api/comm/tile/tile_remote_copy.md) | MTE PUT | 将本卡 A 的 Tile 写到对端对应的槽。 |

```cpp
// 以下别名位于 AllGatherMatmulConfig 内，组装时沿用已有布局和类型。
using BlockMmadScheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;
using BlockCommScheduler = Catccos::Comm::Block::BlockCommSwizzle<IS_DYNAMIC, void, 0>;
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmul<
    GlobalPaddingB, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;
using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>;
```

## 3 传入 Kernel 参数

[AllGather MatMul 的模板参数](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md)确定实现。运行时用 [CocTilingParams 和 KernelParams](../../../utils/info.h) 保存切分配置和数据指针，再按所选 Kernel 的 `Arguments` 字段顺序组装。

| 参数 | 本例中的含义 |
| --- | --- |
| `problemShape` | `[M, N, K]`。注意样例 CSV 的列顺序为 `M,K,N`。 |
| `rankIdx`、`rankSize` | 本卡编号和参与的总卡数。 |
| `commInterval` | 每轮沿 M 处理的 L1 块数。本例 `3 × 128 = 384` 行。 |
| `ptrA`、`ptrB`、`ptrC` | 本卡输入和输出的设备地址。C 要容纳全部来源的结果。 |
| `ptrWB`、`ptrSymmetric` | B 补齐工作区和跨卡交换区。前者按需分配，后者按槽和来源卡分段。 |
| `commCoreSplit` | `[数据方向核数, 卡方向核数]`。 |
| `commBlockShape`、`commTileShape` | 块级和 Tile 级的 `[行数, 列数]`。 |

以上坐标每维使用 `uint32_t`。`commInterval` 的单位随 Kernel 而变，移植时先看目标实现的形状计算。

## 4 执行与验证

```cpp
// 片段位于 main.cpp 的 B 补齐分支。args 已绑定数据和工作区。
using DeviceOp = ConfigPadding::Device;
DeviceOp deviceOp;
deviceOp.Initialize(args);
deviceOp.Run(stream, blockNum, fftsAddr);
```

`blockNum` 由本例的 `GetCoreNumAic()` 获取。`DeviceDGemm::Run` 已在内部同步等待流完成，Host 返回后可将输出拷回检查。读 [Kernel 源码](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp) 时可分别追踪本卡矩阵乘、远端通信、接收槽复用三段逻辑。

建议分别验证一轮整块、末轮不足一块、至少三轮复用槽 0 三种情况。各卡用不同的输入值，更容易查出来源卡顺序颠倒的问题。

## 5 Kernel 层开发

Kernel 层把计算和通信拆成 AIC、AIV 两条路径，并使用核间标志连接双缓冲槽位。

- `operator()<AscendC::AIC>` 负责本地矩阵乘、读取已就绪的接收槽，并在消费完成后发布槽释放标志。
- `operator()<AscendC::AIV>` 负责分轮跨卡搬运，等待生产标志，完成会合后通知 AIC 读取接收槽。
- `Arguments` 保存 Host 传入的形状、设备地址和通信切分，`ToUnderlyingArguments` 将地址转换为设备侧指针。
- 计算和通信分别使用自己的 Scheduler。复用发送或接收槽前，先等待上一轮消费者释放，再进入下一轮。

`ReduceScatter` 需要按归约目标组织接收槽，`AllToAll` 需要按目标卡切分结果，MoE 算子还要维护 Token 数量和前缀和。三类 Kernel 都遵循“生产标志、数据搬运、消费完成、槽位释放”的顺序。

## 5 其他融合模式

| 希望实现的功能 | 重点检查 | 样例 |
| --- | --- | --- |
| 矩阵乘后归约 | 每个结果块何时参与求和，输出保留哪些行。 | [ReduceScatter](../../../examples/matmul_reduce_scatter/README.md) · [AllReduce](../../../examples/matmul_allreduce/README.md) |
| 低精度计算 | A、B 的缩放维度和物理布局。 | [MXFP8 AllGather MatMul](../../../examples/ascend950_fp8_mx_allgather_matmul/README.md) |
| 分层全交换 | 按 N 切出的列数、目标卡号、输出行偏移。 | [QuantMatmul AllToAll](../../../examples/ascend950_quant_matmul_alltoall/README.md) |
| 变长专家通信 | 各专家 Token 数及前缀和，包含零 Token 专家。 | [AllToAllV Grouped MatMul](../../../examples/ascend950_alltoallv_grouped_matmul/README.md) |
| 专家路由与合并 | 路由、专家计算、回传和恢复原始行序。 | [Dispatch FFN Combine](../../../examples/dispatch_ffn_combine/README.md) |
| 量化后再通信 | 数据和缩放因子分开定位，消费前都须就绪。 | [MX Quant AllGather](../../../examples/ascend950_mx_quant_allgather/README.md) |

继续阅读 [双缓冲流水](../design/pipeline.md) · [调测与分析](../FAQ.md)。
