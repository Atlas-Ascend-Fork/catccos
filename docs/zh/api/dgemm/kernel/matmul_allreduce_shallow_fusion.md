# MatMul AllReduce （浅融合）

[English](../../../../en/api/dgemm/kernel/matmul_allreduce_shallow_fusion.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

MatMul AllReduce 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。矩阵乘生成本卡局部结果，通信侧根据就绪标记执行全归约。每张卡得到相同的完整矩阵 C。

## 类模板概述

[`MatmulAllReduceShallowFusion`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L267) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L379) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingA, class PaddingB>
class MatmulAllReduceShallowFusion {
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

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L367)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L344)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。矩阵乘的问题规模，包含 M、N、K 三个维度。 |
| `L1Shape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。单次 L1 计算块的 M、N、K，用于划分计算任务。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。样例传入完整归约矩阵的形状 `[M, N]`。 |
| `ptrA` | `uint8_t*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `uint8_t*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `uint8_t*` | 本卡的全归约结果，形状为 `[M, N]`，各卡均保留完整结果。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `ptrWA` | `uint8_t*` | 矩阵核读取 A 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 A。 |
| `layoutWA` | `LayoutWA` | A 工作区的形状和步长，用于计算块的地址偏移。 |
| `ptrWB` | `uint8_t*` | 矩阵核读取 B 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 B。 |
| `layoutWB` | `LayoutWB` | B 工作区的形状和步长，用于计算块的地址偏移。 |
| `ptrSymmetric` | `uint8_t*` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrSignal` | `uint8_t*` | 通信和计算阶段交换进度标记的信号区地址。 |
| `tag` | `uint32_t` | 本轮全归约写入和等待的信号值，用于区分不同批次。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L294)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`L1Shape`、`commBlockShape`、`layoutA`、`layoutB`、`layoutC`、`layoutWA`、`layoutWB`、`rankSize`、`tag`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 本卡的全归约结果，形状为 `[M, N]`，各卡均保留完整结果。 |
| `ptrWA` | `GM_ADDR` | 矩阵核读取 A 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 A。 |
| `ptrWB` | `GM_ADDR` | 矩阵核读取 B 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 B。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `ptrSignal` | `GM_ADDR` | 通信和计算阶段交换进度标记的信号区地址。 |

### 预处理 Kernel

同头文件中的 `PaddingMatrixNZ` 在矩阵核读取前把 A 或 B 补齐为 NZ 布局。它只负责预处理和布局转换，归约通信仍由 `MatmulAllReduceShallowFusion` 完成。

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 根据分块标记归约各卡的局部乘积。
using Kernel = Catccos::DGemm::Kernel::MatmulAllReduceShallowFusion<
    BlockMmad, void, BlockScheduler, PaddingA, PaddingB>;

Kernel op;
op(params);
```

- [`matmul_allreduce_shallow_fusion`](../../../../../examples/matmul_allreduce_shallow_fusion/README.md) · [`matmul_allreduce_shallow_fusion_device.h`](../../../../../examples/matmul_allreduce_shallow_fusion/matmul_allreduce_shallow_fusion_device.h#L87)

直接依赖　[本卡 UB 发往共享区](../../comm/tile/tile_remote_copy_local_ub_to_shmem.md) · [共享区读入本卡 UB](../../comm/tile/tile_remote_copy_shmem_to_local_ub.md)

## 约束说明

- 各卡的输出形状须一致。启用 `PaddingA` 或 `PaddingB` 时，分别按填充后的布局预留 `ptrWA` 或 `ptrWB`。
- 样例支持 2、4、8、16 卡。同一轮各卡使用相同的同步标记，`ptrSignal` 须独立于数据区。
