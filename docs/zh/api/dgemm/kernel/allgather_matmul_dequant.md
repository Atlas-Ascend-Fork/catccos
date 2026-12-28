# AllGather MatMul Dequant

[English](../../../../en/api/dgemm/kernel/allgather_matmul_dequant.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul Dequant 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。聚集各卡的 A，与本卡 B 相乘，按列应用反量化缩放因子后写入 D。

## 类模板概述

[`AllGatherDequantMatmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant.hpp#L30) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant.hpp#L193) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class PrologueB_, class BlockMmad_, class BlockComm_, class BlockMmadSchedulerForAllgather_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class AllGatherDequantMatmul {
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
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadSchedulerForAllgather_` | `class` | 对聚集后的矩阵分块，为计算核分配矩阵乘任务。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant.hpp#L141)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant.hpp#L125)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrD` | `GM_ADDR` | 反量化后的输出 D，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrScale` | `GM_ADDR` | 长度为 N 的权重反量化缩放因子，按输出列索引。 |
| `ptrWB` | `GM_ADDR` | 在计算前补齐权重 B 所用的工作区地址。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant.hpp#L72)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`ptrA`、`ptrB`、`ptrWB`、`ptrD`、`ptrScale`、`ptrSymmetric`、`commInterval`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutWB` | `LayoutWB` | B 工作区的形状和步长，用于计算块的地址偏移。 |
| `layoutD` | `LayoutD` | 输出 D 的形状和步长，用于计算块的地址偏移。 |
| `layoutScale` | `LayoutScale` | 反量化缩放因子的形状和步长，用于计算块的地址偏移。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 将各来源的反量化结果依次写入 D。
using Kernel = Catccos::DGemm::Kernel::AllGatherDequantMatmul<
    GlobalPaddingB, BlockMmad, BlockComm, BlockSchedulerForAllgather, CommBlockScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h#L101)

直接依赖　[预取与写回](../block/block_mmad_preload_fixpipe.md)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- `ptrScale` 至少包含 N 个值。启用 `PrologueB_` 时，为预处理后的 B 分配 `ptrWB`。
