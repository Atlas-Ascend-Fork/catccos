# AllGather MatMul （MTE）

[English](../../../../en/api/dgemm/kernel/ascend950_allgather_matmul.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。典型场景为 Dense 模型。各卡通过 MTE 聚集 A 的行块，使用本卡 B 计算并按来源卡号拼接 C。

## 类模板概述

[`Ascend950AllGatherMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp#L32) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp#L176) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockScheduler_, class BlockAllGatherScheduler_,
    uint32_t WORKSPACE_STAGES_>
class Ascend950AllGatherMatmul {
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
| `BlockAllGather_` | `class` | 执行 AllGather，按来源卡收集各卡的数据块。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `BlockAllGatherScheduler_` | `class` | 为 AllGather 选择通信对象和待聚集的数据块。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp#L127)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp#L111)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是每卡贡献的行数，K 是公共维度，N 是本卡输出列数。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 本卡输入 A，形状为 `[M, K]`。每轮沿 M 轴贡献一段连续行。 |
| `ptrB` | `GM_ADDR` | 本卡权重 B，形状为 `[K, N]`，不参与 AllGather。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`。第 i 个行块对应来源 i 的 A 与本卡 B 的乘积。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp#L63)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | 本卡输入 A，形状为 `[M, K]`。每轮沿 M 轴贡献一段连续行。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重 B，形状为 `[K, N]`，不参与 AllGather。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `__gm__ ElementC*` | 输出 C，形状为 `[RankSize × M, N]`。第 i 个行块对应来源 i 的 A 与本卡 B 的乘积。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `layoutGatherSrc` | `LayoutGatherSrc` | 聚集前的输入分片的形状和步长，用于计算块的地址偏移。 |
| `allGatherParams` | `BlockAllGatherParams` | AllGather 通信块使用的搬运参数。 |
| `commParams` | `BlockCommParams` | 通信调度器的参数，用于分配分片和选择目标卡。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 用 MTE 聚集当前窗口，再计算对应的 C 行块。
using Kernel = Catccos::DGemm::Kernel::Ascend950AllGatherMatmul<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_allgather_matmul`](../../../../../examples/ascend950_allgather_matmul/README.md) · [`ascend950_allgather_matmul_device.h`](../../../../../examples/ascend950_allgather_matmul/ascend950_allgather_matmul_device.h#L76)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- `commInterval` 与 `WORKSPACE_STAGES_` 均须为正。各卡对称区按相同的窗口行数和缓冲槽数分配。
