# Quant AllGather

[English](../../../../en/api/comm/kernel/quant_allgather.md)

> [代码位置](../../../../../include/catccos/comm/kernel/quant_allgather.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Quant AllGather 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。本卡用同一个缩放因子量化全部输入，再按来源卡号拼接各卡的量化结果。

## 类模板概述

[`QuantAllGather`](../../../../../include/catccos/comm/kernel/quant_allgather.hpp#L49) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/comm/kernel/quant_allgather.hpp#L139) 按核类型特化，仅 AIV 执行任务。

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockQuant_, class BlockAllGather_, class BlockQuantScheduler_, class BlockAllGatherScheduler_,
    uint32_t WORKSPACE_STAGES_>
class QuantAllGather {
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
| `BlockQuant_` | `class` | 对输入块执行量化，输出待通信的低精度数据。 |
| `BlockAllGather_` | `class` | 执行 AllGather，按来源卡收集各卡的数据块。 |
| `BlockQuantScheduler_` | `class` | 确定各核负责的量化块和块内有效范围。 |
| `BlockAllGatherScheduler_` | `class` | 为 AllGather 选择通信对象和待聚集的数据块。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

入口接收 `Params`，输出写入表中的目标地址。

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/quant_allgather.hpp#L79)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。输入展平为 `S = m × n × k` 个元素。每卡贡献完整的 S 个元素。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `magic` | `uint32_t` | 本次通信的标记编号，乘以 FLAG_MAGIC_STRIDE 得到同步标记的起始值。 |
| `commInterval` | `uint32_t` | 结构体保留的通信间隔字段，当前执行路径未用它划分轮次。 |
| `ptrInput` | `__gm__ ElementInput*` | 量化前输入张量的首地址。 |
| `layoutInput` | `LayoutInput` | 输入张量的形状和步长，用于计算块的地址偏移。 |
| `ptrScales` | `__gm__ ElementScale*` | 所有输入元素共用的量化乘数，读取 `ptrScales[0]`。 |
| `ptrOutput` | `__gm__ ElementOutput*` | 按来源卡号拼接，输出 `RankSize × S` 个量化值。 |
| `layoutOutput` | `LayoutOutput` | 输出张量的形状和步长，用于计算块的地址偏移。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `buff` | `__gm__ ElementOutput*[MAX_PEER_RANKS]` | 按卡号索引的通信缓冲区，存放量化结果及同步标记。 |
| `anotherBuff` | `__gm__ ElementOutput*[MAX_PEER_RANKS]` | 另一组通信缓冲区。收尾时清零本卡缓冲区内的就绪和回收标记。 |
| `AllGatherParams` | `typename BlockAllGather::Params` | 量化结果的 AllGather 搬运参数，指定通信块与 Tile 的配置。 |
| `quantParams` | `QuantCommParams` | 量化调度器的配置字段，当前内核未直接读取。 |
| `commParams` | `AllGatherCommParams` | 通信调度器的配置字段，当前内核未直接读取。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 将各卡的量化数据聚集到本卡输出。
using Kernel = Catccos::Comm::Kernel::QuantAllGather<
    BlockQuant, BlockAllToAll, QuantScheduler, AllToAllScheduler, KERNEL_WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_quant_allgather`](../../../../../examples/ascend950_quant_allgather/README.md) · [`quant_allgather_device.h`](../../../../../examples/ascend950_quant_allgather/quant_allgather_device.h#L99)

直接依赖　[跨卡标记读写](../../arch/cross_rank_sync.md) · [整张量量化](../../epilogue/block/block_epilogue_per_tensor_quant.md) · [远端块搬运](../block/comm_block_remote_copy.md)

## 约束说明

- `ptrScales[0]` 须可读。对每卡 `S = m × n × k` 个输入，输出区至少容纳 `RankSize × S` 个量化值。
- `rankSize` 不得超过 `MAX_PEER_RANKS`（128）。`buff` 与 `anotherBuff` 要为各卡提供有效的地址。
