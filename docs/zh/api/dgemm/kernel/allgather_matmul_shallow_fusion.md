# AllGather MatMul （浅融合）

[English](../../../../en/api/dgemm/kernel/allgather_matmul_shallow_fusion.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。通过对称内存聚集 A，结合本卡 B 计算 C。AIV 聚集完 A 后，通过跨核标记通知 AIC 启动矩阵乘。

## 类模板概述

[`AllGatherMatmulShallowFusion`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L21) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L121) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingB, class TensorA_>
class AllGatherMatmulShallowFusion {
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
| `PaddingB` | `class` | 补齐权重 B 的实现类型。传 void 时跳过该步骤。 |
| `TensorA_` | `class` | 描述聚集前的输入 A，提供元素类型和布局。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L111)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L92)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `ptrA` | `uint8_t*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `uint8_t*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `uint8_t*` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `ptrWB` | `uint8_t*` | 矩阵核读取 B 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 B。 |
| `layoutWB` | `LayoutWB` | B 工作区的形状和步长，用于计算块的地址偏移。 |
| `ptrSymmetric` | `uint8_t*` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `layoutWA` | `LayoutWA` | 聚集区内 A 的布局，用于定位每个来源卡的输入分片。 |
| `ptrSignal` | `uint8_t*` | 各卡在多轮聚集之间交换就绪标记的信号区地址。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L52)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`layoutA`、`layoutB`、`layoutC`、`layoutWB`、`layoutWA`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrWB` | `GM_ADDR` | 矩阵核读取 B 的地址。启用补齐时指向补齐后的工作区，否则可直接指向原始 B。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `ptrSignal` | `GM_ADDR` | 各卡在多轮聚集之间交换就绪标记的信号区地址。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 按就绪标记读取聚集数据，计算本卡的完整输出。
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulShallowFusion<
    BlockMmad, void, BlockScheduler, PaddingB, TensorA>;

Kernel op;
op(params);
```

- [`allgather_matmul_shallow_fusion`](../../../../../examples/allgather_matmul_shallow_fusion/README.md) · [`allgather_matmul_shallow_fusion_device.h`](../../../../../examples/allgather_matmul_shallow_fusion/allgather_matmul_shallow_fusion_device.h#L109)

直接依赖　[跨卡 Tile 搬运](../../comm/tile/tile_remote_copy.md) · [本卡 UB 发往共享区](../../comm/tile/tile_remote_copy_local_ub_to_shmem.md)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- 样例支持 2、4、8、16 卡，逐轮将已收集的数据量加倍。每行 FP16 输入须能放入 96 KiB 通信缓冲区。
- 启用 `PaddingB` 时，`ptrWB` 的容量应覆盖 `layoutWB`。同步区 `ptrSignal` 须与数据区分开。
