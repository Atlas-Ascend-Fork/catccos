# AllToAll GMM

[English](../../../../en/api/dgemm/kernel/ascend950_alltoall_gmm.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 MoE 上投影。AIV 从各来源读取已打包的 MXFP8 Token 和缩放因子，按本地专家重排。AIC 等待该专家的分发完成，计算上投影并把结果交给 SwiGLU。

## 类模板概述

[`Ascend950AllToAllGmmKernel`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp#L55) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp#L189) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmadToUb_, class BlockScheduler_, class LocalCopyBlockEpilogue_, class RemoteCommBlockEpilogue_,
    class BlockEpilogueScheduler_, class ElementDispatch_ = typename BlockMmadToUb_::ElementA>
class Ascend950AllToAllGmmKernel {
public:
    using BlockMmadToUb = BlockMmadToUb_;
    using ArchTag = typename BlockMmadToUb::ArchTag;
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
| `BlockMmadToUb_` | `class` | 执行矩阵乘并将结果写入 UB，供后续向量处理使用。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `LocalCopyBlockEpilogue_` | `class` | 提供本地拷贝参数类型。当前打包路径在 AIV 上直接搬运数据。 |
| `RemoteCommBlockEpilogue_` | `class` | 提供跨卡拷贝参数类型。当前路径通过对称内存地址读取对端的打包数据。 |
| `BlockEpilogueScheduler_` | `class` | 根据每卡的专家计数，构造本地各专家沿来源卡方向的前缀和。 |
| `ElementDispatch_` | `class = typename BlockMmadToUb_::ElementA` | 分发阶段输入 Token 的元素类型，默认沿用矩阵乘左输入类型。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

`resource` 是本核的 `Catlass::Arch::Resource<ArchTag>`，供核内缓冲区和流水事件使用。

入口接收 `Params`。矩阵核将上投影结果写入 UB，用回调与 SwiGLU 消费端同步。

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp#L101)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。样例传入 `[M × TOPK, N, K]`。M 是每卡原始 Token 数，N 是上投影宽度，K 是输入宽度。 |
| `ptrA` | `__gm__ ElementDispatch*` | 保留的分发输入地址。当前打包路径从 `symmetricPtr` 读取源数据，矩阵核从 `ptrQuantA` 读取重排后的数据。 |
| `ptrB` | `__gm__ ElementB*` | 各本地专家的上投影权重。样例每个专家按 `[N, K]` 存储 MXFP8 数据。 |
| `ptrQuantA` | `__gm__ ElementA*` | 收到并整理后的量化左矩阵地址，供本地专家矩阵乘读取。 |
| `ptrScaleA` | `__gm__ ElementScaleA*` | 从各来源的打包行中拆出的 A 缩放因子。写入顺序与 `ptrQuantA` 相同。 |
| `ptrScaleB` | `__gm__ ElementScaleB*` | 权重矩阵 B 的缩放因子地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrWorkspace` | `GM_ADDR` | 形状为 `[EP, expertPerRank]` 的前缀和表。每列沿来源卡累加，末行给出各本地专家的总行数。 |
| `ptrDispatchReady` | `__gm__ int32_t*` | 每个本地专家一个分发完成计数器，间隔 64 字节。所有负责该专家的搬运核写完后，矩阵核才能读取。 |
| `ptrSwigluReady` | `__gm__ int32_t*` | 为 SwiGLU 就绪标记保留的地址，当前执行路径未主动读取。 |
| `EP` | `int32_t` | 专家并行组中参与数据交换的卡数。 |
| `expertPerRank` | `int32_t` | 每张卡负责的专家数量。 |
| `maxOutputSize` | `uint32_t` | 样例按 `M × TOPK × RankSize` 预留的行容量。各专家的实际行数取自前缀和表。 |
| `rank` | `uint32_t` | 本卡在通信组中的编号，从 0 开始。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | Token 计数表，形状为 `[RankSize, EP × expertPerRank]`，行对应来源卡，列对应全局专家。 |
| `symmetricPtr` | `GM_ADDR` | 按全局专家排列的对称输入区。每行依次存放量化 Token 和缩放因子，行尾按 32 字节对齐。 |
| `localCopyParams` | `LocalCopyParams` | 本地搬运参数。当前打包路径未直接读取。 |
| `remoteCommParams` | `RemoteCommParams` | 跨卡搬运参数。当前打包路径按实际行宽和每个工作核的行数确定传输范围。 |
| `waitUbFreeCallback` | `Callback` | 计算核写入 UB 前等待上一批结果被消费的回调。 |
| `notifyUbReadyCallback` | `Callback` | UB 中的计算结果准备好后，通知消费者读取的回调。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。`resource` 由当前核的上层算子传入。

```cpp
// 在 Dispatch 与 SwiGLU 之间执行第一段专家矩阵乘。
using Kernel = Catccos::DGemm::Kernel::Ascend950AllToAllGmmKernel<
    Gmm1BlockMmadToUB, Gmm1BlockScheduler, UpLocalCopyBlock, UpRemoteCommBlock, UpCommScheduler,
    ElementDispatch>;

Kernel op;
op(params, resource);
```

- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h#L163)

直接依赖　[专家就绪区布局](../../detail/ascend950_moe_ready.md) · [MX 分组量化](../../comm/block/comm_block_mx_quant.md)

## 约束说明

- `BlockMmadToUb_` 须支持 MX 矩阵乘。门控与上投影的两个输出区合计不能超过 256 KiB UB。
- Dispatch 和 SwiGLU 就绪标记按 64 字节间隔布置，回调须与上下游的 UB 复用顺序匹配。
