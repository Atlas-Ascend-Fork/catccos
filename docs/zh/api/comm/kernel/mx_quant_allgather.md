# MX Quant AllGather

[English](../../../../en/api/comm/kernel/mx_quant_allgather.md)

> [代码位置](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

MX Quant AllGather 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。本卡按组做 MX 量化，再分别聚集量化结果和各组缩放因子。每张卡都得到全部来源的数据。

## 类模板概述

[`MxQuantAllGather`](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp#L50) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp#L122) 按核类型特化，仅 AIV 执行任务。

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockMxQuant_, class BlockAllGather_, class BlockScaleGather_, class BlockMxQuantScheduler_,
    class BlockAllGatherScheduler_, uint32_t WORKSPACE_STAGES_>
class MxQuantAllGather {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::Comm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMxQuant_` | `class` | 按 MX 分组量化数据，输出低精度值和对应的缩放因子。 |
| `BlockAllGather_` | `class` | 执行 AllGather，按来源卡收集各卡的数据块。 |
| `BlockScaleGather_` | `class` | 收集 MX 量化块对应的缩放因子。 |
| `BlockMxQuantScheduler_` | `class` | 将 MX 量化任务分配到各核，确定每个块的输入位置。 |
| `BlockAllGatherScheduler_` | `class` | 为 AllGather 选择通信对象和待聚集的数据块。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

入口接收 `Params`，输出写入表中的目标地址。

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp#L79)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。本卡输入按 `[m, n]` 处理。n 是 32 的倍数，当前路径不使用 k。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 结构体保留的通信间隔字段，当前执行路径未用它划分轮次。 |
| `ptrInput` | `__gm__ ElementInput*` | 量化前输入张量的首地址。 |
| `layoutInput` | `LayoutInput` | 输入布局字段。当前路径按连续的 m 行、每行 n 个元素构造块布局。 |
| `ptrOutput` | `__gm__ ElementOutput*` | 按来源卡号拼接的量化数据，逻辑形状为 `[RankSize × m, n]`。FP4 每字节存放两个值。 |
| `layoutOutput` | `LayoutOutput` | 输出布局字段。当前路径分别按量化数据的打包列数和每行缩放因子数构造块布局。 |
| `ptrMxScale` | `__gm__ ElementScale*` | 按相同行顺序拼接的 E8M0 缩放因子，形状为 `[RankSize × m, n/32]`。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `AllGatherParams` | `typename BlockAllGather::Params` | 量化结果的 AllGather 搬运参数，指定通信块与 Tile 的配置。 |
| `ScaleGatherParams` | `typename BlockScaleGather::Params` | MX 缩放因子的 AllGather 搬运参数。 |
| `quantParams` | `QuantCommParams` | 量化调度器的配置字段，当前内核未直接读取。 |
| `commParams` | `AllGatherCommParams` | 通信调度器的配置字段，当前内核未直接读取。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 在 AIV 上完成 MX 量化和两路 AllGather。
using Kernel = Catccos::Comm::Kernel::MxQuantAllGather<
    BlockMxQuant, BlockAllGather, BlockScaleGather, QuantScheduler, AllToAllScheduler,
    KERNEL_WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_mx_quant_allgather`](../../../../../examples/ascend950_mx_quant_allgather/README.md) · [`mx_quant_allgather_device.h`](../../../../../examples/ascend950_mx_quant_allgather/mx_quant_allgather_device.h#L87)

直接依赖　[跨卡标记读写](../../arch/cross_rank_sync.md) · [MX 分组量化](../block/comm_block_mx_quant.md) · [远端块搬运](../block/comm_block_remote_copy.md)

## 约束说明

- 输入列数 `n` 须为 32 的倍数。`ptrOutput` 按 `[RankSize × m, n]` 预留，FP4 每字节打包两个值。
- 为 `ptrMxScale` 单独预留缩放因子区，每 32 个值对应一个缩放因子。
