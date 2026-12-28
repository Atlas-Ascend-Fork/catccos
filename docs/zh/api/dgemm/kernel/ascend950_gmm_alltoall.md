# GMM AllToAll

[English](../../../../en/api/dgemm/kernel/ascend950_gmm_alltoall.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 MoE 下投影。AIC 等待各专家的 SwiGLU 量化结果，完成对应的分组矩阵乘。AIV 将结果从 UB 写回各来源卡的对称接收区，供后续按路由合并。

## 类模板概述

[`Ascend950GmmAllToAllKernel`](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp#L103) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp#L215) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmadToUb_, class BlockScheduler_, class MetadataScheduler_, uint32_t ReadinessTileM_,
    uint32_t ReadinessTileN_, uint32_t UbCapacityBytes_ = Catlass::Arch::Ascend950::UB_SIZE,
    bool WorldBarrierAtEnd_ = true>
class Ascend950GmmAllToAllKernel {
public:
    using BlockMmadToUb = BlockMmadToUb_;
    using ArchTag = typename BlockMmadToUb::ArchTag;
    struct Params;

    template <int32_t CoreType = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params, Catlass::Arch::Resource<ArchTag> resource);
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMmadToUb_` | `class` | 执行矩阵乘并将结果写入 UB，供后续向量处理使用。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `MetadataScheduler_` | `class` | 分配各专家的 Token 计数、前缀和与目标位置计算任务。 |
| `ReadinessTileM_` | `uint32_t` | 一块 SwiGLU 输出的行数，决定就绪标记在 M 维的粒度。 |
| `ReadinessTileN_` | `uint32_t` | 一块 SwiGLU 输出的列数，用于沿后续矩阵乘的 K 维统计就绪块。 |
| `UbCapacityBytes_` | `uint32_t = Catlass::Arch::Ascend950::UB_SIZE` | 可使用的 UB 容量，单位为字节，默认取 Ascend 950 的 UB 容量。 |
| `WorldBarrierAtEnd_` | `bool = true` | 为 true 时在结束前执行全卡同步。 |
| `CoreType` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

`resource` 是本核的 `Catlass::Arch::Resource<ArchTag>`，供核内缓冲区和流水事件使用。

入口接收 `Params`，输出写入表中的目标地址。

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp#L154)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `Catlass::GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。样例传入 `[M × TOPK, K, N / 2]`。M 为每卡原始 Token 数，K 为原始隐藏维度，N 为上投影宽度。 |
| `EP` | `int32_t` | 专家并行组中参与数据交换的卡数。 |
| `expertPerRank` | `int32_t` | 每张卡负责的专家数量。 |
| `maxOutputSize` | `uint32_t` | 样例按 `M × TOPK × RankSize` 预留的行容量。各专家的实际行数取自前缀和表。 |
| `rank` | `uint32_t` | 本卡在通信组中的编号，从 0 开始。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | Token 计数表，形状为 `[RankSize, EP × expertPerRank]`，行对应来源卡，列对应全局专家。 |
| `ptrCumsumMM` | `__gm__ int32_t*` | 上投影阶段生成的 `[EP, expertPerRank]` 前缀和表。末行给出各本地专家的实际 Token 数。 |
| `ptrA` | `__gm__ ElementA*` | SwiGLU 后重新量化的 MXFP8 输入。每行有 N / 2 个值，按本地专家分组。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 各本地专家的下投影权重。样例每个专家按 `[K, N / 2]` 存储 MXFP8 数据。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrScaleA` | `__gm__ ElementScaleA*` | 左矩阵 A 的缩放因子地址。 |
| `ptrScaleB` | `__gm__ ElementScaleB*` | 权重矩阵 B 的缩放因子地址。 |
| `ptrWorkspace` | `GM_ADDR` | 保存各目标专家数据偏移的工作区地址。 |
| `ptrSwigluReady` | `__gm__ int32_t*` | 按本地专家索引的计数器。矩阵核等待该专家所有行块和列块的 SwiGLU 量化结果就绪。 |
| `symmetricPtr` | `GM_ADDR` | 各来源卡的对称接收区。按目标行偏移写回下投影结果，供后续合并。 |

### 同头文件公开辅助组件

`CopyL0CToTargetUbTla`、`PackedTileCopyTlaToTargetUb` 和 `PackedMxTileCopyTlaToTargetUb` 分别负责把 L0C 结果、普通打包 Tile 和 MX 打包 Tile 搬入目标 UB。它们由 Kernel 的 AIV 路径组合使用，调用方通常通过模板参数选择，不需要单独创建运行时对象。

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。`resource` 由当前核的上层算子传入。

```cpp
// 在 SwiGLU 后执行第二段专家矩阵乘并回传结果。
using Kernel = Catccos::DGemm::Kernel::Ascend950GmmAllToAllKernel<
    DownBlockMmadToAiv1UB, Gmm2BlockScheduler, DownMetadataScheduler, kGmm1M0, kGmm1N0,
    kPhysicalUbBytes, kDownWorldBarrierAtEnd>;

Kernel op;
op(params, resource);
```

- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h#L199)

直接依赖　[专家就绪区布局](../../detail/ascend950_moe_ready.md)

## 约束说明

- 下投影结果须为行主序。两个交替使用的 UB 缓冲区总大小不能超过 `UbCapacityBytes_`。
- `ReadinessTileM_` 和 `ReadinessTileN_` 均须大于 0，且与上游发出就绪标记的分块一致。
