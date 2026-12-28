# AllToAllV GMM

[English](../../../../en/api/dgemm/kernel/alltoallv_gmm_v2.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllToAllV GMM 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 MoE 模型。按各卡发给本地专家的 Token 数收集输入，按专家分组与本卡权重相乘。

## 类模板概述

[`AlltoallvGMMKernel`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L64) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L217) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class LocalCopyBlockEpilogue_,
    class RemoteCommBlockEpilogue_, class BlockEpilogueScheduler_>
class AlltoallvGMMKernel {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(
        Params const& params, Catlass::Arch::Resource<ArchTag> resource = Catlass::Arch::Resource<ArchTag>());
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `ElementGroupList_` | `class` | 描述专家分组列表中单个计数或偏移量的类型。 |
| `LocalCopyBlockEpilogue_` | `class` | 执行专家数据在本卡上的拷贝。 |
| `RemoteCommBlockEpilogue_` | `class` | 执行专家数据的跨卡搬运。 |
| `BlockEpilogueScheduler_` | `class` | 按专家和 Token 分布为各核分配后处理与搬运任务。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

`resource` 是本核的 `Catlass::Arch::Resource<ArchTag>`，供核内缓冲区和流水事件使用。

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L164)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L148)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。矩阵乘的问题规模，包含 M、N、K 三个维度。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `epSize` | `uint32_t` | 专家并行组的卡数，与专家总数共同决定每卡的专家数。 |
| `expertNum` | `uint32_t` | 专家并行组中的专家总数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 矩阵乘结果 C 的写入地址。 |
| `ptrTokenPerExpert` | `GM_ADDR` | 各卡路由到每个专家的 Token 数表。 |
| `ptrWorkspace` | `GM_ADDR` | 先预留 `maxOutputSize × K` 个 `ElementA` 存放接收数据，随后存放专家计数的前缀和表。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L93)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`ptrWorkspace`、`rankSize`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `__gm__ ElementC*` | 矩阵乘结果 C 的写入地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `EP` | `int32_t` | 参与交换的专家并行卡数，转换参数时使用 rankSize。 |
| `expertPerRank` | `int32_t` | 每张卡负责的专家数量。 |
| `maxOutputSize` | `uint32_t` | 按本卡 M × RankSize 预留的最大 Token 行数。 |
| `rank` | `uint32_t` | 本卡在通信组中的编号，从 0 开始。 |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | 各卡路由到每个专家的 Token 数表。 |
| `symmetricPtr` | `GM_ADDR` | 各卡对称内存基址，用于交换专家分片和相关信息。 |
| `ubMoveNum` | `int32_t` | 结构体保留的 UB 搬运计数字段，当前执行路径未读取。 |
| `localCopyParams` | `LocalCopyParams` | 本卡数据拷贝的搬运参数。 |
| `remoteCommParams` | `RemoteCommParams` | 跨卡搬运使用的通信块和 Tile 参数。 |
| `callback` | `Callback` | 一组专家计算完成后执行的回调，用于通知后续处理阶段。 |
| `syncInterval` | `int32_t` | 每完成指定数量的本地专家即执行回调，最后一个专家完成后也会触发。取正整数，构造函数默认为 `INT_MAX`。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。`resource` 由当前核的上层算子传入。

```cpp
// 按 Token 计数收齐各专家的输入，再执行分组矩阵乘。
using Kernel = Catccos::DGemm::Kernel::AlltoallvGMMKernel<
    BlockMmad, BlockScheduler, ElementGroupList, LocalCopyBlock, RemoteCommBlock,
    BlockCommScheduler>;

Kernel op;
op(params, resource);
```

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h#L101)
- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h#L127)
- [`dispatch_gmm`](../../../../../examples/dispatch_gmm/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm/alltoallv_gmm_v2_device.h#L120)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h#L166)

## 约束说明

- `epSize` 须为正且整除 `expertNum`。每卡处理 `expertNum / epSize` 个专家。
- `ptrWorkspace` 先存放 `maxOutputSize × K` 个输入元素，再存放各专家的前缀和。两部分都要预留。
