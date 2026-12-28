# AllGather MatMul （本地矩阵乘优先）

[English](../../../../en/api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。先用本卡 A 和 B 计算本地行块，同时聚集其他卡的 A，再计算远端行块并写入 C。

[查看两卡数据布局与分轮流水](../../../design/pipeline.md)

## 类模板概述

[`AllGatherMatmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L30) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L183) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class PrologueB_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllGatherMatmul {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `PrologueB_` | `class` | 在矩阵乘前补齐权重 B。传 void 时直接读取原始 B。 |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 把本卡 A 的一个行块写入对端的对称接收区。 |
| `BlockMmadScheduler_` | `class` | 为计算核分配本卡及其他来源卡的矩阵乘块。 |
| `BlockCommScheduler_` | `class` | 按输入行块和目标卡号给 AIV 分配 AllGather 任务。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L134)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L119)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数。本例每轮 3 块，每块 128 行。 |
| `ptrA` | `GM_ADDR` | 本卡输入 A 的地址，形状为 M × K。 |
| `ptrB` | `GM_ADDR` | 本卡权重 B 的地址，逻辑形状为 K × N。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrWB` | `GM_ADDR` | 在计算前补齐权重 B 所用的工作区地址。 |
| `ptrSymmetric` | `GM_ADDR` | 接收其他卡输入 A 的对称内存，按缓冲槽和来源卡分段。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L68)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`commInterval`、`ptrA`、`ptrB`、`ptrC`、`ptrWB`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `layoutWB` | `LayoutWB` | B 工作区的形状和步长，用于计算块的地址偏移。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 将本地矩阵乘与其他卡的 A 传输重叠。
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmul<
    GlobalPaddingB, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L82)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- 启用 `PrologueB_` 时须提供 `ptrWB`。对称区按分轮后的行数、来源卡数和缓冲槽数预留。
