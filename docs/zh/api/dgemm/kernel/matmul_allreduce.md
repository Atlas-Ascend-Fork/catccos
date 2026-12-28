# MatMul AllReduce

[English](../../../../en/api/dgemm/kernel/matmul_allreduce.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

MatMul AllReduce 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。先计算本卡乘积，通过 ReduceScatter 完成分片归约，再用 AllGather 得到每张卡的完整结果 D。

## 类模板概述

[`MatmulAllReduce`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L30) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L167) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockReduceScatter_, class BlockAllGather_, class BlockMmadScheduler_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class MatmulAllReduce {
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
| `BlockReduceScatter_` | `class` | 归约各卡计算结果并将结果分片分给各卡。 |
| `BlockAllGather_` | `class` | 执行 AllGather，按来源卡收集各卡的数据块。 |
| `BlockMmadScheduler_` | `class` | 将矩阵乘块分配给计算核，确定每个块的坐标和边界。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L126)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L110)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。矩阵乘的问题规模，包含 M、N、K 三个维度。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮每个计算核负责的块数，乘以参与的核数得到每轮的计算块总数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrD` | `GM_ADDR` | 本卡的全归约结果，形状为 `[M, N]`。各卡对局部乘积执行 ReduceScatter 后，通过 AllGather 取得完整结果。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L61)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`ptrA`、`ptrB`、`ptrSymmetric`、`ptrD`、`commInterval`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `reduceScatterParams` | `ReduceScatterParams` | 执行归约和分片分发的通信块配置。 |
| `allGatherParams` | `AllGatherParams` | AllGather 通信块使用的搬运参数。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |
| `layoutD` | `LayoutD` | 输出 D 的形状和步长，用于计算块的地址偏移。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 依次用 ReduceScatter 和 AllGather 完成全归约。
using Kernel = Catccos::DGemm::Kernel::MatmulAllReduce<
    BlockMmad, BlockReduceScatter, BlockAllGather, BlockMmadScheduler, BlockScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`matmul_allreduce`](../../../../../examples/matmul_allreduce/README.md) · [`matmul_allreduce_device.h`](../../../../../examples/matmul_allreduce/matmul_allreduce_device.h#L79)

## 约束说明

- 各卡的局部乘积形状须一致，输出 D 需要容纳完整的 `[M, N]` 矩阵。
- `commInterval` 须为正。通信轮次按参与计算的核数和每核处理的块数划分。
