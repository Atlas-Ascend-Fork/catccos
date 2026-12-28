# GMM AllToAllV

[English](../../../../en/api/dgemm/kernel/gmm_alltoallv_v2.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

GMM AllToAllV 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 MoE 模型。按本地专家计算分组矩阵乘，再将各组结果按不同 Token 数发回目标卡。可将接收结果从对称区拷到本卡输出。

## 类模板概述

[`GMMAlltoallvKernel`](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp#L66) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp#L166) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class LocalCopyBlockEpilogue_,
    class RemoteCommBlockEpilogue_, class BlockEpilogueScheduler_>
class GMMAlltoallvKernel {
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
| `LocalCopyBlockEpilogue_` | `class` | 执行专家数据在本卡上的拷贝。 |
| `RemoteCommBlockEpilogue_` | `class` | 执行专家数据的跨卡搬运。 |
| `BlockEpilogueScheduler_` | `class` | 按专家和 Token 分布为各核分配后处理与搬运任务。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

`resource` 是本核的 `Catlass::Arch::Resource<ArchTag>`，供核内缓冲区和流水事件使用。

入口接收 `Params`，输出写入表中的目标地址。

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp#L93)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。矩阵乘的问题规模，包含 M、N、K 三个维度。 |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `__gm__ ElementC*` | 可选的本卡输出地址。若非空，全卡同步后从对称接收区复制 `[M, N]` 的结果。若为空，结果留在对称区。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `ptrWorkspace` | `GM_ADDR` | 先预留 `maxOutputSize × N` 个 `ElementC` 存放局部乘积，随后存放专家计数的前缀和表。 |
| `EP` | `int32_t` | 专家并行组中参与数据交换的卡数。 |
| `expertPerRank` | `int32_t` | 每张卡负责的专家数量。 |
| `maxOutputSize` | `uint32_t` | 为变长专家数据预留的最大行数，用于计算工作区各段偏移。 |
| `rank` | `uint32_t` | 本卡在通信组中的编号，从 0 开始。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | 各卡路由到每个专家的 Token 数表。 |
| `symmetricPtr` | `GM_ADDR` | 各卡对称内存基址，用于交换专家分片和相关信息。 |
| `ubMoveNum` | `int32_t` | 结构体保留的 UB 搬运计数字段，当前执行路径未读取。 |
| `localCopyParams` | `LocalCopyParams` | 本卡数据拷贝的搬运参数。 |
| `remoteCommParams` | `RemoteCommParams` | 跨卡搬运使用的通信块和 Tile 参数。 |
| `callback` | `Callback` | 处理下一组专家前执行的回调，用于等待上游数据就绪。 |
| `syncInterval` | `int32_t` | 在本地专家编号为此值的整数倍时调用回调，包含编号 0。取正整数，构造函数默认为 `INT_MAX`。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。`resource` 由当前核的上层算子传入。

```cpp
// 专家计算结束后按各卡实际需要的 Token 数回传。
using Kernel = Catccos::DGemm::Kernel::GMMAlltoallvKernel<
    BlockMmad, BlockScheduler, ElementGroupList, DownLocalCopyBlock, DownRemoteCommBlock,
    DownCommScheduler>;

Kernel op;
op(params, resource);
```

- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h#L170)
- [`gmm_alltoallv_v2`](../../../../../examples/gmm_alltoallv_v2/README.md) · [`gmm_alltoallv_v2_device.h`](../../../../../examples/gmm_alltoallv_v2/gmm_alltoallv_v2_device.h#L114)

## 约束说明

- `ptrWorkspace` 先存放 `maxOutputSize × N` 个结果元素，再存放前缀和。两部分都要预留。
- 传入非空 `ptrC` 时，为本地拷贝预留 `[M, N]` 的空间。保留对称区结果时可传空指针。
