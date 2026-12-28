# AllGather MatMul Dequant Bias

[English](../../../../en/api/dgemm/kernel/allgather_matmul_dequant_bias.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul Dequant Bias 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。聚集各卡的 A，与本卡 B 相乘，结合偏置和反量化缩放因子得到 C。

## 类模板概述

[`AllGatherDequantMatmulBias`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L30) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L178) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadSchedulerForAllgather_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllGatherDequantMatmulBias {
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
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadSchedulerForAllgather_` | `class` | 对聚集后的矩阵分块，为计算核分配矩阵乘任务。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L131)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L115)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrScale` | `GM_ADDR` | 长度为 N 的权重反量化缩放因子，按输出列索引。 |
| `ptrBias` | `GM_ADDR` | 长度为 N 的偏置，按输出列索引。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L62)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`ptrA`、`ptrB`、`ptrC`、`ptrScale`、`ptrBias`、`ptrSymmetric`、`commInterval`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutB` | 结果矩阵 C 的布局。字段声明为 `LayoutB`，构造时由 `LayoutC` 初始化，两个类型须兼容。 |
| `layoutScale` | `LayoutScale` | 反量化缩放因子的形状和步长，用于计算块的地址偏移。 |
| `layoutBias` | `LayoutBias` | 偏置的形状和步长，用于计算块的地址偏移。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 用同一列对应的偏置和缩放因子处理该列的计算结果。
using Kernel = Catccos::DGemm::Kernel::AllGatherDequantMatmulBias<
    BlockMmad, BlockComm, BlockSchedulerForAllgather, CommBlockScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h#L96)

直接依赖　[带偏置的双缓冲矩阵乘](../block/block_mmad_pingpong_bias_fixpipe.md)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- `ptrBias` 与 `ptrScale` 按输出列索引，两者都须覆盖 N 列。
