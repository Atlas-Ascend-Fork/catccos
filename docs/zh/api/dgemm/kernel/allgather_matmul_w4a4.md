# AllGather MatMul W4A4

[English](../../../../en/api/dgemm/kernel/allgather_matmul_w4a4.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul W4A4 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。聚集各卡的低精度输入，完成 4 位矩阵乘，再结合逐列和逐 Token 的缩放因子将累加结果 C 反量化为 D。

## 类模板概述

[`AllGatherW4A4Matmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L29) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L166) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockEpilogue_, class BlockComm_, class BlockMmadSchedulerForAllgather_,
    class BlockSchedulerForDequantInAiv_, class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class AllGatherW4A4Matmul {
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
| `BlockEpilogue_` | `class` | 结合权重和逐 Token 的缩放因子，对累加结果做反量化并输出 D。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadSchedulerForAllgather_` | `class` | 对聚集后的矩阵分块，为计算核分配矩阵乘任务。 |
| `BlockSchedulerForDequantInAiv_` | `class` | 为 AIV 分配反量化任务，定位需要处理的累加结果块。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L131)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L114)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 矩阵乘的累加结果，形状为 `[RankSize × M, N]`。后处理将其反量化并写入 D。 |
| `ptrD` | `GM_ADDR` | 反量化后的输出 D，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrScale` | `GM_ADDR` | 长度为 N 的权重反量化缩放因子，按输出列索引。 |
| `ptrPerTokenScale` | `GM_ADDR` | 长度为 `RankSize × M` 的逐 Token 反量化缩放因子，按聚集后的行号索引。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。转换时保留传入的行数，列数取本卡 A 的完整宽度 K。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L60)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`ptrA`、`ptrB`、`ptrC`、`ptrD`、`ptrScale`、`ptrPerTokenScale`、`ptrSymmetric`、`commInterval`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutC` | 矩阵乘累加结果的布局，用于按块读取并反量化。 |
| `layoutD` | `LayoutD` | 输出 D 的形状和步长，用于计算块的地址偏移。 |
| `layoutScale` | `LayoutScale` | 反量化缩放因子的形状和步长，用于计算块的地址偏移。 |
| `layoutPerTokenScale` | `LayoutPerTokenScale` | 逐 Token 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 先将累加结果写入 C，再反量化到 D。
using Kernel = Catccos::DGemm::Kernel::AllGatherW4A4Matmul<
    BlockMmad, BlockEpilogue, BlockComm, BlockSchedulerForAllgather, BlockSchedulerForDequantInAiv,
    CommBlockScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_w4a4`](../../../../../examples/allgather_matmul_w4a4/README.md) · [`allgather_matmul_w4a4_device.h`](../../../../../examples/allgather_matmul_w4a4/allgather_matmul_w4a4_device.h#L127)

直接依赖　[INT4 行主序拷贝](../../comm/tile/copy_int4_rowmajor.md)

## 约束说明

- `ptrScale` 覆盖 N 列，`ptrPerTokenScale` 覆盖聚集后的 `RankSize × M` 行。
- 按各自的元素类型为 `ptrC` 和 `ptrD` 分配 `[RankSize × M, N]` 的存储空间。
