# AllToAllV GMM Dequant

[English](../../../../en/api/dgemm/kernel/alltoallv_gmm_dequant_v2.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllToAllV GMM Dequant 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 MoE 模型。按每个专家的 Token 数从各卡收集输入，分组执行矩阵乘并反量化，供后续激活计算使用。

## 类模板概述

[`AlltoallvGmmDequantKernel`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp#L52) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp#L147) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class RemoteCommBlockEpilogue_,
    class BlockEpilogueScheduler_>
class AlltoallvGmmDequantKernel {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params, Catlass::Arch::Resource<ArchTag> resource);
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `ElementGroupList_` | `class` | 描述专家分组列表中单个计数或偏移量的类型。 |
| `RemoteCommBlockEpilogue_` | `class` | 执行专家数据的跨卡搬运。 |
| `BlockEpilogueScheduler_` | `class` | 按专家和 Token 分布为各核分配后处理与搬运任务。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

`resource` 是本核的 `Catlass::Arch::Resource<ArchTag>`，供核内缓冲区和流水事件使用。

入口接收 `Params`，输出写入表中的目标地址。

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp#L83)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。矩阵乘的问题规模，包含 M、N、K 三个维度。 |
| `EP` | `int32_t` | 专家并行组中参与数据交换的卡数。 |
| `expertPerRank` | `int32_t` | 每张卡负责的专家数量。 |
| `rank` | `uint32_t` | 本卡在通信组中的编号，从 0 开始。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `__gm__ ElementC*` | 矩阵乘结果 C 的写入地址。 |
| `ptrScale` | `__gm__ ElementScale*` | 权重侧的反量化缩放因子地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `layoutScale` | `LayoutScale` | 反量化缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrPerTokenScale` | `GM_ADDR` | 逐 Token 的反量化缩放因子地址。 |
| `ptrTokenPerExpert` | `GM_ADDR` | 各卡路由到每个专家的 Token 数表。 |
| `ptrCumsumMM` | `GM_ADDR` | 各专家 Token 数的前缀和地址，用于定位分组计算的行区间。 |
| `symmetricPtr` | `GM_ADDR` | 各卡对称内存基址，用于交换专家分片和相关信息。 |
| `remoteCommParams` | `RemoteCommParams` | 跨卡搬运使用的通信块和 Tile 参数。 |
| `callback` | `Callback` | 一组专家计算完成后执行的回调，用于通知后续处理阶段。 |
| `syncInterval` | `int32_t` | 每完成指定数量的本地专家即执行回调，最后一个专家完成后也会触发。取正整数，构造函数默认为 `INT_MAX`。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。`resource` 由当前核的上层算子传入。

```cpp
// 在专家分发后计算分组乘积并执行反量化。
using Kernel = Catccos::DGemm::Kernel::AlltoallvGmmDequantKernel<
    BlockMmad, BlockScheduler, ElementGroupList, RemoteCommBlock, BlockCommScheduler>;

Kernel op;
op(params, resource);
```

- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h#L161)

## 约束说明

- `syncInterval` 必须大于 0。`ptrCumsumMM` 需要可写空间来记录专家的 Token 前缀和。
- 权重缩放因子和逐 Token 缩放因子分别与专家权重、路由后的 Token 顺序一致。
