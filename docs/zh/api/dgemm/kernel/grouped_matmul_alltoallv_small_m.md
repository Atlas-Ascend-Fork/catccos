# Grouped MatMul AllToAllV (Small M)

[English](../../../../en/api/dgemm/kernel/grouped_matmul_alltoallv_small_m.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Grouped MatMul AllToAllV 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 MoE 模型。面向每个专家接收行数较少的场景。先计算专家乘积，再根据全局 Token 数表搬运各卡的结果分片。

## 类模板概述

[`GroupedMatmulAlltoAllvSmallM`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L20) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L132) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class TensorC_>
class GroupedMatmulAlltoAllvSmallM {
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
| `BlockEpilogue_` | `class` | 按各专家的 Token 分布搬运矩阵乘结果，完成 AllToAllV。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `TensorC_` | `class` | 描述矩阵乘输出 C 的元素类型和布局。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L119)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L99)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。矩阵乘的问题规模，包含 M、N、K 三个维度。 |
| `localExpertNum` | `uint32_t` | 当前卡负责的本地专家数。 |
| `globalTokensPerExpert` | `uint8_t*` | INT32 计数表，形状为 `[RankSize, RankSize × localExpertNum]`。每列对应一个全局专家，沿首维求和得到该专家的计算行数。 |
| `ptrA` | `uint8_t*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `uint8_t*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrWC` | `uint8_t*` | 暂存分组矩阵乘结果的工作区地址，供 AllToAllV 读取。 |
| `layoutWC` | `LayoutWC` | 中间结果 C 的形状和步长，用于计算块的地址偏移。 |
| `smPtr` | `uint8_t*` | 存放跨卡数据的对称内存基址。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrC` | `uint8_t*` | 矩阵乘结果 C 的写入地址。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L58)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`localExpertNum`、`layoutA`、`layoutB`、`layoutWC`、`layoutC`、`rankSize`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `globalTokensPerExpert` | `GM_ADDR` | INT32 计数表，形状为 `[RankSize, RankSize × localExpertNum]`。每列对应一个全局专家，沿首维求和得到该专家的计算行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrWC` | `GM_ADDR` | 暂存分组矩阵乘结果的工作区地址，供 AllToAllV 读取。 |
| `smPtr` | `GM_ADDR` | 存放跨卡数据的对称内存基址。 |
| `ptrC` | `GM_ADDR` | 矩阵乘结果 C 的写入地址。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 按小批量 Token 分布交换专家乘积。
using Kernel = Catccos::DGemm::Kernel::GroupedMatmulAlltoAllvSmallM<
    BlockMmad, void, BlockScheduler, TensorC>;

Kernel op;
op(params);
```

- [`grouped_matmul_alltoallv_small_m`](../../../../../examples/grouped_matmul_alltoallv_small_m/README.md) · [`grouped_matmul_alltoallv_small_m_device.h`](../../../../../examples/grouped_matmul_alltoallv_small_m/grouped_matmul_alltoallv_small_m_device.h#L43)

直接依赖　[跨卡 Tile 搬运](../../comm/tile/tile_remote_copy.md)

## 约束说明

- `globalTokensPerExpert` 须覆盖全部来源卡与全局专家的计数，形状为 `[RankSize, RankSize × localExpertNum]`。按 `layoutWC` 为中间结果预留 `ptrWC`。
- UB 缓冲区总量 `BUFFER_NUM × COMPUTE_LENGTH × sizeof(ElementC)` 不得超过 `ArchTag::UB_SIZE`。
