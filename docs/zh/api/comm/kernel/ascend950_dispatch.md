# Dispatch

[English](../../../../en/api/comm/kernel/ascend950_dispatch.md)

> [代码位置](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 MoE Dispatch。样例在 `M ≥ 512` 时使用此模板。先将量化后的 Token 按目标卡重排到暂存区，再分块发送到各卡接收区。

## 类模板概述

该模板提供 `CanImplement(Params const&)`，在下发前检查通信块、路由表、UB 容量和 RankSize 等约束。

[`Ascend950Dispatch`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L59) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L192) 按核类型特化，仅 AIV 执行任务。

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockDispatch_, class BlockCommScheduler_ = Block::BlockCommSchedulerDispatch,
    class BlockQuantize_ = Block::BlockQuantizeBf16Int8>
class Ascend950Dispatch {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::Comm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockDispatch_` | `class` | 先按目标卡整理 Token，再将连续数据块发送到各卡接收区。 |
| `BlockCommScheduler_` | `class = Block::BlockCommSchedulerDispatch` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `BlockQuantize_` | `class = Block::BlockQuantizeBf16Int8` | 对分发前的 Token 做量化，生成量化数据及缩放因子。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L141)。

#### Host · [`Arguments`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L102)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `gemmShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。样例传入 `[M, 1, H]`，M 为本卡输入 Token 数，H 为每行的隐藏维度。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。样例传入 `[commBlockM, H]`，H 是每个 Token 的隐藏维度。 |
| `rankIdx` | `uint32_t = {0}` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t = {0}` | 参与本次通信的总卡数，即 RankSize。 |
| `groupSize` | `uint32_t = {1}` | 同一通信组内的卡数，用于判断对端是否处于本组。 |
| `commInterval` | `uint32_t = {1}` | 每个工作核在一轮处理的通信块数，用它确定本轮覆盖的 Token 行数。 |
| `numTopk` | `uint32_t = {0}` | 每个 Token 选中的专家数量。 |
| `numExperts` | `uint32_t = {0}` | 路由表覆盖的专家总数。 |
| `numOutputTokens` | `uint32_t = {0}` | 本卡输出缓冲区的行容量。实际接收行数取自前缀和表的末行、本卡所在列。 |
| `hasTopkWeights` | `bool = {false}` | 指示是否随 Token 一并传递 TopK 路由权重。 |
| `ptrX` | `GM_ADDR = {nullptr}` | 本卡待分发的输入 Token 矩阵地址。 |
| `ptrTopkIdx` | `GM_ADDR = {nullptr}` | 每个 Token 选择的 TopK 专家编号表。 |
| `ptrTopkWeights` | `GM_ADDR = {nullptr}` | 每个 Token 的 TopK 路由权重，随 hasTopkWeights 开关使用。 |
| `ptrNumTokensPerRank` | `GM_ADDR = {nullptr}` | 长度为 RankSize 的发送计数。同一 Token 命中同一张卡上的多个专家时，只计一次。 |
| `ptrIsTokenInRank` | `GM_ADDR = {nullptr}` | Token 与目标卡的对应表，标明每个 Token 是否需要发往该卡。 |
| `ptrRankPrefixMatrix` | `GM_ADDR = {nullptr}` | `[RankSize, RankSize]` 前缀和表。`[s, d]` 表示来源 0 至 s 发往目标 d 的累计行数。 |
| `ptrSymmetric` | `GM_ADDR = {nullptr}` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `symmetricRecvXOffset` | `uint64_t = {0}` | 接收区中 Token 数据相对对称内存基址的字节偏移。 |
| `symmetricRecvTopkIdxOffset` | `uint64_t = {0}` | 接收区中 TopK 专家编号相对对称内存基址的字节偏移。 |
| `symmetricRecvTopkWeightsOffset` | `uint64_t = {0}` | 接收区中 TopK 权重相对对称内存基址的字节偏移。 |
| `symmetricRecvSrcIdxOffset` | `uint64_t = {0}` | 接收区中源 Token 索引相对对称内存基址的字节偏移。 |
| `symmetricStageXOffset` | `uint64_t = {0}` | 暂存区中 Token 数据相对对称内存基址的字节偏移。 |
| `symmetricStageTopkIdxOffset` | `uint64_t = {0}` | 暂存区中 TopK 专家编号相对对称内存基址的字节偏移。 |
| `symmetricStageTopkWeightsOffset` | `uint64_t = {0}` | 暂存区中 TopK 权重相对对称内存基址的字节偏移。 |
| `symmetricStageSrcIdxOffset` | `uint64_t = {0}` | 暂存区中源 Token 索引相对对称内存基址的字节偏移。 |
| `ptrRecvX` | `GM_ADDR = {nullptr}` | 目标卡接收并整理后的 Token 数据地址。 |
| `ptrRecvTopkIdx` | `GM_ADDR = {nullptr}` | 接收后的本地专家编号，未命中本卡的槽位填 −1。 |
| `ptrRecvTopkWeights` | `GM_ADDR = {nullptr}` | 启用权重时，保留命中本卡的路由权重，其余槽位填 0。 |
| `ptrRecvSrcIdx` | `GM_ADDR = {nullptr}` | 每个接收 Token 在来源卡输入中的行号。来源卡由前缀和表确定。 |
| `ptrQuantX` | `GM_ADDR = {nullptr}` | 分发前量化得到的 Token 数据地址。 |
| `ptrQuantScales` | `GM_ADDR = {nullptr}` | 分发前量化生成的逐 Token 缩放因子地址。 |
| `symmetricStageScalesOffset` | `uint64_t = {0}` | 暂存区中量化缩放因子相对对称内存基址的字节偏移。 |
| `symmetricRecvScalesOffset` | `uint64_t = {0}` | 接收区中量化缩放因子相对对称内存基址的字节偏移。 |
| `ptrRecvScales` | `GM_ADDR = {nullptr}` | 每个接收 Token 的反量化缩放因子，与 `ptrRecvX` 的行一一对应。 |

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L82)

与上表同名、同类型的字段沿用相同含义，包括 `commInterval`、`numTopk`、`numExperts`、`numOutputTokens`、`hasTopkWeights`、`ptrQuantX`、`ptrQuantScales`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | 由 `gemmShape`、卡数、卡号、按目标统计的发送数和跨卡前缀和表构造。 |
| `ptrX` | `__gm__ InputElement* = {nullptr}` | 本卡待分发的输入 Token 矩阵地址。 |
| `ptrTopkIdx` | `__gm__ ElementTopkIdx* = {nullptr}` | 每个 Token 选择的 TopK 专家编号表。 |
| `ptrTopkWeights` | `__gm__ ElementTopkW* = {nullptr}` | 每个 Token 的 TopK 路由权重，随 hasTopkWeights 开关使用。 |
| `ptrIsTokenInRank` | `__gm__ uint8_t* = {nullptr}` | Token 与目标卡的对应表，标明每个 Token 是否需要发往该卡。 |
| `blockDispatchParams` | `BlockDispatchParams = {}` | 分发块使用的路由、卡号、对称区偏移和接收地址。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 按目标卡重排量化后的 Token，再将各块发送到对应接收区。
using Kernel = Catccos::Comm::Kernel::Ascend950Dispatch<
    BlockDispatch, BlockCommScheduler, BlockQuantize>;

Kernel op;
op(params);
```

- [`ascend950_dispatch`](../../../../../examples/ascend950_dispatch/README.md) · [`ascend950_dispatch_device.h`](../../../../../examples/ascend950_dispatch/ascend950_dispatch_device.h#L46)

直接依赖　[按路由分发 Token](../block/comm_block_dispatch.md) · [路由分发调度](../block/comm_block_scheduler_dispatch.md) · [BF16 行量化](../block/block_quantize.md)

## 约束说明

- `M`、`H` 和 `commInterval` 均须大于 0。卡数和每个 Token 的路由数分别受 `BlockDispatch::MAX_RANKS` 和 `BlockDispatch::MAX_TOPK` 限制。
- 指定 Top-k 路由时，专家总数须为正且能被 RankSize 整除。提供权重时，`numTopk` 须大于 0。
- 量化组件须支持当前隐藏维度 H。提供 INT8 量化区、FP32 缩放因子区和接收端缩放因子区。
