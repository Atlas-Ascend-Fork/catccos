# BlockCommSchedulerDispatch

[English](../../../../en/api/comm/block/comm_block_scheduler_dispatch.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Dispatch 算子的 Block 层路由调度实现，适用于 Ascend 950PR&950DT 系列产品 平台。

适用算子　Dispatch　·　模型类型　MoE

**继承关系** `DispatchProblemShape` 和 `BlockCommSchedulerDispatch` 是独立的非模板结构体。后者的 `ProblemShape` 是前者的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`DispatchProblemShape`](#dispatchproblemshape) | 保存本卡输入形状、路由计数及全局前缀矩阵。 |
| [`DispatchProblemShape::m`](#dispatchproblemshapem) | 返回本卡输入 Token 数 M。 |
| [`DispatchProblemShape::k`](#dispatchproblemshapek) | 返回每个 Token 的特征数 K。 |
| [`DispatchProblemShape::rankSize`](#dispatchproblemshaperanksize) | 返回总卡数。 |
| [`DispatchProblemShape::rankIdx`](#dispatchproblemshaperankidx) | 返回本卡编号。 |
| [`DispatchProblemShape::numTokensPerRank`](#dispatchproblemshapenumtokensperrank) | 查询发往目标卡的 Token 数。 |
| [`DispatchProblemShape::rankPrefix`](#dispatchproblemshaperankprefix) | 返回从来源卡 0 到 `srcRankIdx` 向 `dstRankIdx` 发送的 Token 总数，包含当前来源卡。 |
| [`BlockCommSchedulerDispatch::GetDestinationRank`](#blockcommschedulerdispatchgetdestinationrank) | 根据本卡编号、分组和访问次序选取目标卡。 |
| [`BlockCommSchedulerDispatch`](#blockcommschedulerdispatch) | 根据目标卡和通信窗口划分各轮任务。 |
| [`BlockCommSchedulerDispatch::GetCommLoops`](#blockcommschedulerdispatchgetcommloops) | 返回完成当前问题所需的通信轮数。 |
| [`BlockCommSchedulerDispatch::GetCoreLoops`](#blockcommschedulerdispatchgetcoreloops) | 返回每轮任务数上限，与轮次无关。尾块须再按有效行数裁剪。 |
| [`BlockCommSchedulerDispatch::GetDstRankIdx`](#blockcommschedulerdispatchgetdstrankidx) | 查询任务对应的目标卡号。 |
| [`BlockCommSchedulerDispatch::Begin`](#blockcommschedulerdispatchbegin) | 返回本轮的任务迭代器。 |
| [`BlockCommSchedulerDispatch::GetBlockOffset`](#blockcommschedulerdispatchgetblockoffset) | 将任务号或迭代位置换算成当前块在矩阵中的偏移。 |
| [`BlockCommSchedulerDispatch::GetRemapperSrc`](#blockcommschedulerdispatchgetremappersrc) | 生成源矩阵的坐标映射。 |
| [`BlockCommSchedulerDispatch::GetRemapperDst`](#blockcommschedulerdispatchgetremapperdst) | 生成目标矩阵的坐标映射。 |
| [`BlockCommSchedulerDispatch::RemapActualBlockShape`](#blockcommschedulerdispatchremapactualblockshape) | 结合源和目标的边界，得到可安全处理的块大小。 |

## 接口说明

### `DispatchProblemShape`

**源码** [`comm_block_scheduler_dispatch.hpp` L38](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L38) · `Catccos::Comm::Block`

### 功能说明

保存本卡输入形状、路由计数及全局前缀矩阵。

### 函数原型

```cpp
DispatchProblemShape(
    UnderlyingProblemShape const originProblemShape, uint32_t rankSize, uint32_t rankIdx,
    GM_ADDR ptrNumTokensPerRank, GM_ADDR ptrRankPrefixMatrix);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `originProblemShape` | `UnderlyingProblemShape const` | `GemmCoord` 为 `[M, N, K]`，三维，每维 `uint32_t`。此处只读 M（Token 行数）和 K（每行特征数）。 |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |
| `rankIdx` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `ptrNumTokensPerRank` | `GM_ADDR` | 本卡发往各目标卡的 Token 数，INT32，长度为 RankSize。 |
| `ptrRankPrefixMatrix` | `GM_ADDR` | 按来源卡、目标卡排列的 INT32 行主序前缀和表，形状为 `[RankSize, RankSize]`。 |

### 约束说明

`rankIdx` 小于 `rankSize`。计数和前缀矩阵按 INT32 存储，并在调度期间保持有效。

### 调用示例

```cpp
// 根据本卡 Token 统计和全局前缀矩阵描述 Dispatch 输入。
DispatchProblemShape problemShape(originProblemShape, rankSize, rankIdx, ptrNumTokensPerRank, ptrRankPrefixMatrix);
```

### `DispatchProblemShape::m`

**源码** [`comm_block_scheduler_dispatch.hpp` L49](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L49) · `Catccos::Comm::Block`

### 功能说明

返回本卡输入 Token 数 M。

### 函数原型

```cpp
uint32_t m() const;
```

### 参数说明

无显式参数。

### 约束说明

读取输入 Token 总行数。一个 Token 可以发往多个目标，实际发送行数应按目标分别统计。

### 调用示例

```cpp
// 确定要扫描的本卡 Token 数。
auto rows = problemShape.m();
```

### `DispatchProblemShape::k`

**源码** [`comm_block_scheduler_dispatch.hpp` L52](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L52) · `Catccos::Comm::Block`

### 功能说明

返回每个 Token 的特征数 K。

### 函数原型

```cpp
uint32_t k() const;
```

### 参数说明

无显式参数。

### 约束说明

读取逻辑 K 维。需要字节数时还须结合 Token 的元素类型。

### 调用示例

```cpp
// 构造覆盖输入全部列的通信块。
auto columns = problemShape.k();
```

### `DispatchProblemShape::rankSize`

**源码** [`comm_block_scheduler_dispatch.hpp` L55](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L55) · `Catccos::Comm::Block`

### 功能说明

返回总卡数。

### 函数原型

```cpp
uint32_t rankSize() const;
```

### 参数说明

无显式参数。

### 约束说明

这里的卡数覆盖整个通信域，包含本卡。

### 调用示例

```cpp
// 分配按目标卡统计行数的表。
auto destinations = problemShape.rankSize();
```

### `DispatchProblemShape::rankIdx`

**源码** [`comm_block_scheduler_dispatch.hpp` L58](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L58) · `Catccos::Comm::Block`

### 功能说明

返回本卡编号。

### 函数原型

```cpp
uint32_t rankIdx() const;
```

### 参数说明

无显式参数。

### 约束说明

本卡编号从 0 开始，在当前通信域内有效。

### 调用示例

```cpp
// 选取本卡作为发送方的前缀矩阵行。
auto source = problemShape.rankIdx();
```

### `DispatchProblemShape::numTokensPerRank`

**源码** [`comm_block_scheduler_dispatch.hpp` L62](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L62) · `Catccos::Comm::Block`

### 功能说明

查询发往目标卡的 Token 数。

### 函数原型

```cpp
uint32_t numTokensPerRank(uint32_t dstRankIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dstRankIdx` | `uint32_t` | 目标卡号，从 0 开始。 |

### 约束说明

`dstRankIdx` 须小于总卡数，计数数组须已准备好，且每项均为非负数。

### 调用示例

```cpp
// 获取发往指定卡的暂存区行数。
auto rows = problemShape.numTokensPerRank(dstRankIdx);
```

### `DispatchProblemShape::rankPrefix`

**源码** [`comm_block_scheduler_dispatch.hpp` L69](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L69) · `Catccos::Comm::Block`

### 功能说明

返回按来源卡累计到 `srcRankIdx` 为止、发往 `dstRankIdx` 的总行数。

### 函数原型

```cpp
uint32_t rankPrefix(uint32_t srcRankIdx, uint32_t dstRankIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `srcRankIdx` | `uint32_t` | 来源卡号，从 0 开始。 |
| `dstRankIdx` | `uint32_t` | 目标卡号，从 0 开始。 |

### 约束说明

两个卡号均须小于 `rankSize`。来源卡 `s` 在目标卡 `d` 的接收区间为 `[begin, rankPrefix(s, d))`，其中 `begin` 为上一来源的累计行数，首个来源从 0 开始。

### 调用示例

```cpp
// 根据前序来源已经占用的行数，定位本卡的写入区。
auto begin = rankIdx == 0 ? 0 : problemShape.rankPrefix(rankIdx - 1, dstRankIdx);
```

### `BlockCommSchedulerDispatch::GetDestinationRank`

**源码** [`comm_block_scheduler_dispatch.hpp` L110](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L110) · `Catccos::Comm::Block`

### 功能说明

根据本卡编号、分组和访问次序选取目标卡。

### 函数原型

```cpp
static uint32_t GetDestinationRank(
    uint32_t rankSize, uint32_t rankIdx, uint32_t groupSize, uint32_t destinationStep);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |
| `rankIdx` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `groupSize` | `uint32_t` | 调度时每组连续卡号的数量。传 0 或大于 RankSize 时，按 RankSize 处理。 |
| `destinationStep` | `uint32_t` | 目标卡访问序号，取值范围为 `[0, RankSize)`。 |

### 约束说明

`rankSize` 须大于 0。步号从 0 到 `rankSize - 1`，组大小为 0 时把所有卡视为一组。

### 调用示例

```cpp
// 预先计算第 step 次访问的目标卡。
auto peer = BlockCommSchedulerDispatch::GetDestinationRank(rankSize, rankIdx, groupSize, step);
```

### `BlockCommSchedulerDispatch`

**源码** [`comm_block_scheduler_dispatch.hpp` L197](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L197) · `Catccos::Comm::Block`

### 功能说明

[RoutingLists](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L176) 由 [InitRouting](comm_block_dispatch.md#接口说明) 在 UB 内生成。`inputSplitList`、`inputOffsetList` 和 `outputOffsetList` 分别按目标卡记录发送行数、暂存区起始行和对端接收区起始行。`dstOrder` 将访问次序映射为目标卡号。

### 函数原型

```cpp
BlockCommSchedulerDispatch(
    ProblemShape const& problemShape_, uint32_t commShapeM_, MatrixCoord const& blockShape_,
    RoutingLists const& routing_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `commShapeM_` | `uint32_t` | 本轮通信或接收窗口的行数。 |
| `blockShape_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `routing_` | `RoutingLists const&` | 按目标整理的路由任务列表。 |

### 约束说明

`commShapeM` 与块行列数须为正。路由表由 `InitRouting` 填充，须一直保留到发送结束。

### 调用示例

```cpp
// 分阶段发送时，按目的卡分配各轮通信块。
auto routing = dispatch.InitRouting(problemShape);
BlockCommSchedulerDispatch scheduler(problemShape, commShapeM, blockShape, routing);
```

### `BlockCommSchedulerDispatch::GetCommLoops`

**源码** [`comm_block_scheduler_dispatch.hpp` L213](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L213) · `Catccos::Comm::Block`

### 功能说明

返回完成当前问题所需的通信轮数。

### 函数原型

```cpp
uint32_t GetCommLoops() const;
```

### 参数说明

无显式参数。

### 约束说明

统计本卡各目的卡所需轮数的最大值，至少为 1，空分片须在搬运前跳过。

### 调用示例

```cpp
// 计算本卡分阶段 Dispatch 的通信轮数。
auto rounds = scheduler.GetCommLoops();
```

### `BlockCommSchedulerDispatch::GetCoreLoops`

**源码** [`comm_block_scheduler_dispatch.hpp` L216](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L216) · `Catccos::Comm::Block`

### 功能说明

返回每轮任务数上限，与轮次无关。尾块须再按有效行数裁剪。

### 函数原型

```cpp
uint32_t GetCoreLoops(uint32_t commIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

该上限与轮号无关。最后一轮要根据目标卡实际行数裁剪。

### 调用示例

```cpp
// 获取本轮遍历的候选任务数。
auto tasks = scheduler.GetCoreLoops(commIdx);
```

### `BlockCommSchedulerDispatch::GetDstRankIdx`

**源码** [`comm_block_scheduler_dispatch.hpp` L224](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L224) · `Catccos::Comm::Block`

### 功能说明

查询任务对应的目标卡号。

### 函数原型

```cpp
uint32_t GetDstRankIdx(uint32_t taskIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `taskIdx` | `uint32_t` | 当前访问次序或待分配任务序号。 |

### 约束说明

`taskIdx` 为当前通信轮中的线性任务号，路由顺序表必须已初始化。

### 调用示例

```cpp
// 按交错顺序选取当前块的目标卡。
auto dstRankIdx = scheduler.GetDstRankIdx(it.taskIdx);
```

### `BlockCommSchedulerDispatch::Begin`

**源码** [`comm_block_scheduler_dispatch.hpp` L241](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L241) · `Catccos::Comm::Block`

### 功能说明

返回的 [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L229) 记录任务号和遍历上限。每次 `Next()` 将任务号增加 `GetBlockNum() × GetSubBlockNum()`，到达本轮任务上限后 `End()` 返回 `true`。

### 函数原型

```cpp
Iter Begin(uint32_t commIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

所有 AIV 子核参与，迭代步长为 `GetBlockNum() × GetSubBlockNum()`。先检查 `End()`。

### 调用示例

```cpp
// 每个 AIV 核按自己的步长遍历任务。
for (auto it = scheduler.Begin(commIdx); !it.End(); it.Next()) {
    auto offset = scheduler.GetBlockOffset(it);
}
```

### `BlockCommSchedulerDispatch::GetBlockOffset`

**源码** [`comm_block_scheduler_dispatch.hpp` L248](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L248) · `Catccos::Comm::Block`

### 功能说明

将任务号或迭代位置换算成当前块在矩阵中的偏移。

### 函数原型

```cpp
SymmMatrixCoord GetBlockOffset(Iter const& iter) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `iter` | `Iter const&` | 由调度器返回的当前位置，按同一调度器的顺序推进。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

传入当前轮未结束的迭代器，返回值尚未计入目标卡的暂存区起点。

### 调用示例

```cpp
// 从任务中取出源卡、目标卡和块内行列偏移。
auto offset = scheduler.GetBlockOffset(it);
```

### `BlockCommSchedulerDispatch::GetRemapperSrc`

**源码** [`comm_block_scheduler_dispatch.hpp` L304](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L304) · `Catccos::Comm::Block`

### 功能说明

生成源矩阵的坐标映射。

### 函数原型

```cpp
const RemapperSrc GetRemapperSrc(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

只适用于已按目的卡排列的暂存区，传入当前轮次。

### 调用示例

```cpp
// 定位本卡暂存区中发给目标卡的数据。
auto remapperSrc = scheduler.GetRemapperSrc(commIdx);
auto src = remapperSrc(offset);
```

### `BlockCommSchedulerDispatch::GetRemapperDst`

**源码** [`comm_block_scheduler_dispatch.hpp` L307](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L307) · `Catccos::Comm::Block`

### 功能说明

生成目标矩阵的坐标映射。

### 函数原型

```cpp
const RemapperDst GetRemapperDst(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

接收区须按各来源在前缀矩阵中的顺序排列。使用与源映射相同的轮号。

### 调用示例

```cpp
// 定位对端接收区中留给本卡的位置。
auto remapperDst = scheduler.GetRemapperDst(commIdx);
auto dst = remapperDst(offset);
```

### `BlockCommSchedulerDispatch::RemapActualBlockShape`

**源码** [`comm_block_scheduler_dispatch.hpp` L310](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L310) · `Catccos::Comm::Block`

### 功能说明

结合源和目标的边界，得到可安全处理的块大小。

### 函数原型

```cpp
MatrixCoord RemapActualBlockShape(SymmMatrixCoord const& blockOffset, RemapperSrc const& remapperSrc) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `SymmMatrixCoord const&` | `[row, column, local, remote]`，四维，每维 `uint32_t`。前两维为块起点的行列偏移，后两维为本卡和对端卡号。 |
| `remapperSrc` | `RemapperSrc const&` | 对应矩阵的坐标映射，描述分片的起点和范围。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

按本轮源分片的剩余行列裁剪。空块不下发搬运。

### 调用示例

```cpp
// 最后一轮只发送该目标卡剩余的 Token。
auto actual = scheduler.RemapActualBlockShape(offset, remapperSrc);
```

引用此文件　[按路由分发 Token](comm_block_dispatch.md) · [分阶段路由分发](../kernel/ascend950_dispatch.md)
