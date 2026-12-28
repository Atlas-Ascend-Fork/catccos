# Quant AllToAll

[English](../../../../en/api/comm/kernel/quant_alltoall.md)

> [代码位置](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Quant AllToAll 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。本卡将展平的输入按目标卡均分，用每个目标对应的缩放因子量化，再按来源卡号拼接收到的分片。

## 类模板概述

[`QuantAllToAll`](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L48) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L128) 按核类型特化，仅 AIV 执行任务。

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockQuant_, class BlockAllToAll_, class BlockQuantScheduler_, class BlockAllToAllScheduler_,
    uint32_t WORKSPACE_STAGES_>
class QuantAllToAll {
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
| `BlockAllToAll_` | `class` | 在各卡间交换分片，将当前块发往目标卡。 |
| `BlockQuantScheduler_` | `class` | 确定各核负责的量化块和块内有效范围。 |
| `BlockAllToAllScheduler_` | `class` | 按卡号和分片位置分配 AllToAll 搬运任务。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

入口接收 `Params`，输出写入表中的目标地址。

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L75)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。输入展平为 `S = m × n × k` 个元素。按目标等分，S 须能被 RankSize 整除。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `magic` | `uint32_t` | 本次通信的标记编号，乘以 FLAG_MAGIC_STRIDE 得到同步标记的起始值。 |
| `commInterval` | `uint32_t` | 结构体保留的通信间隔字段，当前执行路径未用它划分轮次。 |
| `ptrInput` | `__gm__ ElementInput*` | 量化前输入张量的首地址。 |
| `layoutInput` | `LayoutInput` | 输入张量的形状和步长，用于计算块的地址偏移。 |
| `ptrScales` | `__gm__ ElementScale*` | 长度为 RankSize 的量化乘数数组，发送给目标 j 的分片使用 `ptrScales[j]`。 |
| `ptrOutput` | `__gm__ ElementOutput*` | 按来源卡号拼接，每个来源贡献 `S / RankSize` 个量化值，输出共 S 个元素。 |
| `layoutOutput` | `LayoutOutput` | 输出张量的形状和步长，用于计算块的地址偏移。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `buff` | `__gm__ ElementOutput**` | 按卡号索引的通信缓冲区，存放量化结果及同步标记。 |
| `anotherBuff` | `__gm__ ElementOutput**` | 另一组通信缓冲区。收尾时清零本卡缓冲区内的就绪和回收标记。 |
| `allToAllParams` | `typename BlockAllToAll::Params` | 按目标卡交换分片时使用的通信块配置。 |
| `quantParams` | `QuantCommParams` | 量化调度器的配置字段，当前内核未直接读取。 |
| `commParams` | `AllToAllCommParams` | 通信调度器的配置字段，当前内核未直接读取。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 对不同目标应用不同的缩放因子，交换量化后的等长分片。
using Kernel = Catccos::Comm::Kernel::QuantAllToAll<
    BlockQuant, BlockAllToAll, QuantScheduler, AllToAllScheduler, KERNEL_WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_quant_alltoall`](../../../../../examples/ascend950_quant_alltoall/README.md) · [`quant_alltoall_device.h`](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h#L99)

直接依赖　[跨卡标记读写](../../arch/cross_rank_sync.md) · [整张量量化](../../epilogue/block/block_epilogue_per_tensor_quant.md) · [远端块搬运](../block/comm_block_remote_copy.md)

## 约束说明

- `S = m × n × k` 须能被 RankSize 整除。每卡输出 S 个量化值。
- `ptrScales` 至少提供 RankSize 个值，顺序与目标卡号一致。
