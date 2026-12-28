# MatMul ReduceScatter （浅融合）

[English](../../../../en/api/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

MatMul ReduceScatter 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。按行划分归约目标卡，按 N 方向块的就绪进度归约各卡的局部乘积。可通过 `nBlocksPerChunk` 选择如何合并就绪通知。

## 类模板概述

[`MatmulReduceScatterShallowFusion`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L19) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L139) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingA, class PaddingB>
class MatmulReduceScatterShallowFusion {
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
| `BlockEpilogue_` | `class` | 保留的模板参数。当前实现未实例化该类型，样例传入 `void`。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `PaddingA` | `class` | 补齐左矩阵 A 的实现类型。传 void 时跳过该步骤。 |
| `PaddingB` | `class` | 补齐权重 B 的实现类型。传 void 时跳过该步骤。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L127)。

**请显式设置 `nBlocksPerChunk`。** 样例使用 0。字段初值 1 既不满足 `useFullSync` 也不满足 `useChunkReady`，当前 [AIV 分支](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L377)在此值下不会调用 `ReduceScatterTile`。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L101)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。m 是切分前的总行数，等于样例运行脚本的 `M × RankSize`。 |
| `L1Shape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。单次 L1 计算块的 M、N、K，用于划分计算任务。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。样例传入 `[m / RankSize, n]`，每张卡负责连续的 `m / RankSize` 行。 |
| `ptrA` | `uint8_t*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `uint8_t*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `uint8_t*` | 本卡归约输出的首地址，形状为 `[m / RankSize, n]`。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `ptrWA` | `uint8_t*` | 矩阵核读取 A 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 A。 |
| `layoutWA` | `LayoutWA` | A 工作区的形状和步长，用于计算块的地址偏移。 |
| `ptrWB` | `uint8_t*` | 矩阵核读取 B 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 B。 |
| `layoutWB` | `LayoutWB` | B 工作区的形状和步长，用于计算块的地址偏移。 |
| `ptrSymmetric` | `uint8_t*` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `ptrSyncFlags` | `uint8_t*` | 记录各分块就绪与结束状态的同步标记区。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `syncValue` | `uint32_t = {1}` | 本次任务等待或写入的同步标记值。 |
| `needDoneSignal` | `uint32_t = {0}` | 启用分块同步时，非零值表示通信完成后通知其他卡可以复用工作区。 |
| `nBlocksPerChunk` | `uint32_t = {1}` | 0 表示全卡同步后归约，大于 1 时按指定数量的 N 向块分组归约。样例显式传 0。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L46)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`L1Shape`、`commBlockShape`、`layoutA`、`layoutB`、`layoutC`、`layoutWA`、`layoutWB`、`rankSize`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 本卡归约输出的首地址，形状为 `[m / RankSize, n]`。 |
| `ptrWA` | `GM_ADDR` | 矩阵核读取 A 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 A。 |
| `ptrWB` | `GM_ADDR` | 矩阵核读取 B 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 B。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `ptrSyncFlags` | `GM_ADDR` | 记录各分块就绪与结束状态的同步标记区。 |
| `syncValue` | `uint32_t` | 本次任务等待或写入的同步标记值。 |
| `needDoneSignal` | `uint32_t` | 启用分块同步时，非零值表示通信完成后通知其他卡可以复用工作区。 |
| `nBlocksPerChunk` | `uint32_t` | 0 表示全卡同步后归约，大于 1 时按指定数量的 N 向块分组归约。样例显式传 0。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 根据当前分片的同步标记归约各来源的结果。
using Kernel = Catccos::DGemm::Kernel::MatmulReduceScatterShallowFusion<
    BlockMmad, void, BlockScheduler, PaddingA, PaddingB>;

Kernel op;
op(params);
```

- [`matmul_reduce_scatter_shallow_fusion`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/README.md) · [`matmul_reduce_scatter_shallow_fusion_device.h`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/matmul_reduce_scatter_shallow_fusion_device.h#L86)

直接依赖　[共享区读入本卡 UB](../../comm/tile/tile_remote_copy_shmem_to_local_ub.md)

## 约束说明

- `problemShape.m()` 为切分前总行数，须能被 RankSize 整除。输出 C 按每卡行数分配。
- 启用 N 方向分块时各卡须使用一致的 `nBlocksPerChunk` 和 `syncValue`。复用同一同步区时逐轮递增 `syncValue`。
