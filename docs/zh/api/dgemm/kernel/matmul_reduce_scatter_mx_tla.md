# MX MatMul ReduceScatter

[English](../../../../en/api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

MX MatMul ReduceScatter 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。典型场景为 Dense 模型。按 MX 分组缩放因子计算局部乘积，沿行切分并归约各来源的结果，每卡仅保留本卡分片。

## 类模板概述

[`MatmulReduceScatterMxTla`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L33) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L186) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class MatmulReduceScatterMxTla {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadScheduler_` | `class` | 将矩阵乘块分配给计算核，确定每个块的坐标和边界。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L143)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L125)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是分片前的总行数，须能被 RankSize 整除。每卡先计算 `[M, K]` 与 `[K, N]` 的局部乘积。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮每个计算核负责的块数，乘以参与的核数得到每轮的计算块总数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrMxScaleA` | `GM_ADDR` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `ptrMxScaleB` | `GM_ADDR` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `ptrD` | `GM_ADDR` | 本卡归约输出，形状为 `[M / RankSize, N]`。第 j 卡保留沿行均分后的第 j 段。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L71)

与上表同名、同类型的字段沿用相同含义，包括 `rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`，四维，每维 `uint32_t`。由 Host 转换为 `[M / RankSize, N, K, RankSize]`。首维是本卡输出行数，末维是总卡数。 |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `layoutMxScaleA` | `LayoutMxScaleA` | A 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `layoutMxScaleB` | `LayoutMxScaleB` | B 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrD` | `__gm__ ElementD*` | 本卡归约输出，形状为 `[M / RankSize, N]`。第 j 卡保留沿行均分后的第 j 段。 |
| `layoutD` | `LayoutC` | 输出 D 的形状和步长，用于计算块的地址偏移。 |
| `layoutTagComm` | `LayoutTagComm` | 通信缓冲区的布局标记，供构造张量视图和定位分片使用。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | 通信调度器的分块及分核配置，用于计算当前任务的卡号和坐标。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 先做 MX 矩阵乘，再按行完成 ReduceScatter。
using Kernel = Catccos::DGemm::Kernel::MatmulReduceScatterMxTla<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_fp4_mx_matmul_reduce_scatter`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/README.md) · [`ascend950_fp4_mx_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/ascend950_fp4_mx_matmul_reduce_scatter_device.h#L76)
- [`ascend950_mxfp8_matmul_reduce_scatter`](../../../../../examples/ascend950_mxfp8_matmul_reduce_scatter/README.md) · [`ascend950_mxfp8_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_mxfp8_matmul_reduce_scatter/ascend950_mxfp8_matmul_reduce_scatter_device.h#L79)

直接依赖　[分布式行主序布局](../../layout/dist_matrix.md)

## 约束说明

- `M` 须能被 RankSize 整除。每卡在 D 中保留对应的 `[M / RankSize, N]` 分片。
- `ptrMxScaleA` 和 `ptrMxScaleB` 均须有效。沿 K 轴每 32 个元素对应一个缩放因子，按各自的 MX 布局存放。
- 核组数与 `commInterval` 的乘积须为 RankSize 的正整数倍，保证每轮计算块能均分给各目标卡。
