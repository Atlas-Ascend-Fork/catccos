# CommBlockDispatch

[English](../../../../en/api/comm/block/comm_block_dispatch.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Dispatch 算子的 Block 层 Token 分发实现，适用于 Ascend 950PR&950DT 系列产品 平台。

适用算子　Dispatch　·　模型类型　MoE

**继承关系** `CommBlockDispatch` 是类模板。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlockDispatch`](#commblockdispatch) | 初始化 Token 分发对象，划分路由表与搬运缓冲区。 |
| [`InitBlockLoop`](#initblockloop) | 开始分块循环前初始化搬运所需的同步事件。 |
| [`FinalizeBlockLoop`](#finalizeblockloop) | 块循环结束后收尾，保证后续操作可复用核内资源。 |
| [`InitRouting`](#initrouting) | 根据发送量和接收前缀和生成 [RoutingLists](comm_block_scheduler_dispatch.md#接口说明)，记录各段偏移和目标卡访问顺序。 |
| [`RepackToStage`](#repacktostage) | 按目标卡重排 Token 和路由元数据，写入中转区。 |
| [`SendDirect`](#senddirect) | 在 UB 内收集选中的 Token 和路由信息，直接写入对端接收区，跳过 GM 暂存。 |
| [`CommBlockDispatch::operator()`](#commblockdispatchoperator) | 按二维 Tile 搬运一个字段。源和目标须为行主序且元素类型相同。 |
| [`Complete`](#complete) | 把接收区的有效行复制到输出。若输出与对称缓冲区共用地址，则跳过相应复制。 |

## 模板参数

```cpp
template <
    class DispatchPolicy_, class ElementToken_, class ElementScale_, class ElementTopkIdx_, class ElementTopkW_,
    class ElementIdx_, template <class> class TileRemoteCopy_, class CopyGmToUb_, class CopyUbToGm_, class TileSwizzle_,
    uint32_t MAX_RANKS_ = 1024, uint32_t MAX_TOPK_ = 128>
class CommBlockDispatch;
```

### [`CommBlockDispatch`](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L43)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | 选择架构、流水级数和实现特化的策略类型。 |
| `ElementToken_` | `class` | 路由 Token 中每个特征的元素类型。 |
| `ElementScale_` | `class` | 每个 Token 的缩放因子类型。仅在 Token 使用 `float8_e4m3_t` 或 `int8_t` 时搬运缩放因子。 |
| `ElementTopkIdx_` | `class` | 每个 Token 的 Top-K 专家编号，支持 `int32_t` 和 `int64_t`。 |
| `ElementTopkW_` | `class` | 每个 Token 的 Top-K 路由权重类型。 |
| `ElementIdx_` | `class` | 原始 Token 行号，支持 `int32_t` 和 `int64_t`。 |
| `TileRemoteCopy_` | `template <class> class` | 单个 Tile 的远端读写实现，决定搬运方向。 |
| `CopyGmToUb_` | `class` | 将输入 Token 从 GM 搬入本卡 UB 的 Tile 类型。 |
| `CopyUbToGm_` | `class` | 将 UB 中的数据写回 GM 的 Tile 类型。 |
| `TileSwizzle_` | `class` | 块内 Tile 的遍历顺序。 |
| `MAX_RANKS_` | `uint32_t = 1024` | 预留路由表时支持的最大卡数。 |
| `MAX_TOPK_` | `uint32_t = 128` | 每个 Token 最多可选的专家数。 |

## 运行参数

### [`Params`](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L100)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankIdx` | `uint32_t = 0` | 本卡在当前通信组内的编号，从 0 开始。 |
| `rankSize` | `uint32_t = 0` | 总卡数，即 RankSize。 |
| `groupSize` | `uint32_t = 1` | 同一通信组中连续编号的卡数。 |
| `numTokens` | `uint32_t = 0` | 本卡输入 Token 总行数。 |
| `hidden` | `uint32_t = 0` | 每个 Token 的有效特征数。 |
| `numTopk` | `uint32_t = 0` | 每个 Token 选中的专家数。 |
| `numExperts` | `uint32_t = 0` | 全部专家总数。 |
| `hasTopkWeights` | `bool = false` | 指示是否同时传递路由权重。 |
| `ptrQuantScales` | `__gm__ ElementScale* = nullptr` | 本卡每个输入 Token 的量化缩放因子地址。 |
| `ptrRecvScales` | `__gm__ ElementScale* = nullptr` | 本卡接收到的 Token 缩放因子输出地址。 |
| `stageScalesOffset` | `uint64_t = 0` | 暂存区量化缩放因子相对对称区基址的字节偏移。 |
| `recvScalesOffset` | `uint64_t = 0` | 接收区量化缩放因子相对对称区基址的字节偏移。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。本轮负责的通信块大小。 |
| `ptrSymmetric` | `GM_ADDR = nullptr` | 当前卡的对称内存基址。 |
| `recvXOffset` | `uint64_t = 0` | 接收区 Token 特征相对对称区基址的字节偏移。 |
| `recvTopkIdxOffset` | `uint64_t = 0` | 接收区专家索引相对对称区基址的字节偏移。 |
| `recvTopkWeightsOffset` | `uint64_t = 0` | 接收区路由权重相对对称区基址的字节偏移。 |
| `recvSrcIdxOffset` | `uint64_t = 0` | 接收区原始行号相对对称区基址的字节偏移。 |
| `stageXOffset` | `uint64_t = 0` | 暂存区 Token 特征相对对称区基址的字节偏移。 |
| `stageTopkIdxOffset` | `uint64_t = 0` | 暂存区专家索引相对对称区基址的字节偏移。 |
| `stageTopkWeightsOffset` | `uint64_t = 0` | 暂存区路由权重相对对称区基址的字节偏移。 |
| `stageSrcIdxOffset` | `uint64_t = 0` | 暂存区原始行号相对对称区基址的字节偏移。 |
| `ptrRecvX` | `__gm__ ElementToken* = nullptr` | 接收区 Token 特征的起始地址。 |
| `ptrRecvTopkIdx` | `__gm__ ElementTopkIdx* = nullptr` | 接收区专家索引的起始地址。 |
| `ptrRecvTopkWeights` | `__gm__ ElementTopkW* = nullptr` | 接收区路由权重的起始地址。 |
| `ptrRecvSrcIdx` | `__gm__ ElementIdx* = nullptr` | 接收区原始行号的起始地址。 |

## 接口说明

### `CommBlockDispatch`

**源码** [`comm_block_dispatch.hpp` L135](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L135) · `Catccos::Comm::Block`

### 功能说明

初始化 Token 分发对象，划分路由表与搬运缓冲区。

### 函数原型

```cpp
CommBlockDispatch(Catlass::Arch::Resource<ArchTag>& resource, Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `params_` | `Params const&` | 当前特化的配置，字段见本页的运行参数。 |

### 约束说明

`rankSize` 和 `numTopk` 不得超过模板上限。各字段、路由表与缓冲槽合计须能放入本核 UB。

### 调用示例

```cpp
// 在 Dispatch 的 AIV 核上划分数据区和路由表空间。
BlockDispatch dispatch(resource, params);
```

### `InitBlockLoop`

**源码** [`comm_block_dispatch.hpp` L187](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L187) · `Catccos::Comm::Block`

### 功能说明

开始分块循环前初始化搬运所需的同步事件。

### 函数原型

```cpp
void InitBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

进入本核的分块循环前调用一次，配对使用 `FinalizeBlockLoop`。

### 调用示例

```cpp
// 在本核首次使用 UB 槽之前设置流水事件。
dispatch.InitBlockLoop();
```

### `FinalizeBlockLoop`

**源码** [`comm_block_dispatch.hpp` L197](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L197) · `Catccos::Comm::Block`

### 功能说明

块循环结束后收尾，保证后续操作可复用核内资源。

### 函数原型

```cpp
void FinalizeBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

须在 `InitBlockLoop` 之后调用。该操作只收尾本核的搬运流水，跨卡同步仍由调用方安排。

### 调用示例

```cpp
// 处理完末块后，等本核的 UB 槽全部可复用。
dispatch.FinalizeBlockLoop();
```

### `InitRouting`

**源码** [`comm_block_dispatch.hpp` L208](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L208) · `Catccos::Comm::Block`

### 功能说明

根据发送量和接收前缀和生成 [RoutingLists](comm_block_scheduler_dispatch.md#接口说明)，记录各段偏移和目标卡访问顺序。

### 函数原型

```cpp
BlockCommSchedulerDispatch::RoutingLists InitRouting(ProblemShape const& problemShape);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape` | `ProblemShape const&` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |

### 约束说明

路由计数与前缀矩阵须已就绪。返回值引用该对象的 UB 表，在使用期间不能覆盖。

### 调用示例

```cpp
// 按目标卡整理发送计数、收发偏移和访问顺序。
auto routing = dispatch.InitRouting(problemShape);
```

### `RepackToStage`

**源码** [`comm_block_dispatch.hpp` L242](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L242) · `Catccos::Comm::Block`

### 功能说明

按目标卡重排 Token 和路由元数据，写入中转区。

### 函数原型

```cpp
void RepackToStage(
    ProblemShape const& problemShape, AscendC::GlobalTensor<uint8_t> const& gmX,
    AscendC::GlobalTensor<ElementTopkIdx> const& gmTopkIdx, AscendC::GlobalTensor<ElementTopkW> const& gmTopkWeight,
    AscendC::GlobalTensor<uint8_t> const& gmIsTokenInRank);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape` | `ProblemShape const&` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `gmX` | `AscendC::GlobalTensor<uint8_t> const&` | 按字节访问的输入 Token 数据，每行占 `hidden × sizeof(ElementToken)` 字节。 |
| `gmTopkIdx` | `AscendC::GlobalTensor<ElementTopkIdx> const&` | 行主序专家编号表，形状为 `[numTokens, numTopk]`。 |
| `gmTopkWeight` | `AscendC::GlobalTensor<ElementTopkW> const&` | 与专家编号一一对应的路由权重，`hasTopkWeights` 为真时读取。 |
| `gmIsTokenInRank` | `AscendC::GlobalTensor<uint8_t> const&` | 形状为 `[numTokens, RankSize]` 的路由掩码。非零表示该 Token 需要发往对应卡。 |

### 约束说明

先调用 `InitRouting`。掩码中发往各卡的有效行数须与路由计数一致。跨核读取暂存区前须同步。

### 调用示例

```cpp
// 分阶段发送时，先把同一目标卡的 Token 排到一起。
dispatch.RepackToStage(problemShape, gmX, gmTopkIdx, gmTopkWeight, gmIsTokenInRank);
```

### `SendDirect`

**源码** [`comm_block_dispatch.hpp` L252](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L252) · `Catccos::Comm::Block`

### 功能说明

在 UB 内收集选中的 Token 和路由信息，直接写入对端接收区，跳过 GM 暂存。

### 函数原型

```cpp
void SendDirect(
    ProblemShape const& problemShape, AscendC::GlobalTensor<uint8_t> const& gmX,
    AscendC::GlobalTensor<ElementTopkIdx> const& gmTopkIdx, AscendC::GlobalTensor<ElementTopkW> const& gmTopkWeight,
    AscendC::GlobalTensor<uint8_t> const& gmIsTokenInRank);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape` | `ProblemShape const&` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `gmX` | `AscendC::GlobalTensor<uint8_t> const&` | 按字节访问的输入 Token 数据，每行占 `hidden × sizeof(ElementToken)` 字节。 |
| `gmTopkIdx` | `AscendC::GlobalTensor<ElementTopkIdx> const&` | 行主序专家编号表，形状为 `[numTokens, numTopk]`。 |
| `gmTopkWeight` | `AscendC::GlobalTensor<ElementTopkW> const&` | 与专家编号一一对应的路由权重，`hasTopkWeights` 为真时读取。 |
| `gmIsTokenInRank` | `AscendC::GlobalTensor<uint8_t> const&` | 形状为 `[numTokens, RankSize]` 的路由掩码。非零表示该 Token 需要发往对应卡。 |

### 约束说明

先调用 `InitRouting`。接收区须按各来源的前缀偏移分配，不能与在途输入重叠。

### 调用示例

```cpp
// 直发模式跳过 GM 暂存，按目标卡写入最终接收区。
dispatch.SendDirect(problemShape, gmX, gmTopkIdx, gmTopkWeight, gmIsTokenInRank);
```

### `CommBlockDispatch::operator()`

**源码** [`comm_block_dispatch.hpp` L454](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L454) · `Catccos::Comm::Block`

### 功能说明

按二维 Tile 搬运一个字段。源和目标须为行主序且元素类型相同。

### 函数原型

```cpp
template <class ElementSrc, class LayoutSrc, class ElementDst, class LayoutDst>
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);
```

### 参数说明

`ElementSrc` 和 `ElementDst` 分别为源和目标元素类型，`LayoutSrc` 和 `LayoutDst` 分别为源和目标布局，由实参推导。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入张量在当前块的起点。 |
| `layoutSrc` | `LayoutSrc const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | 输出张量在当前块的起点。 |
| `layoutDst` | `LayoutDst const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `actualCommBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `rankIdx` | `uint32_t` | 本次通信访问的对端卡号。 |

### 约束说明

源和目标均须为 `RowMajor`，且元素类型相同。任一维为 0 时不搬运。

### 调用示例

```cpp
// 分阶段发送时，在已定位的源块与对端接收块之间搬运一个字段。
dispatch(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape, rankIdx);
```

### `Complete`

**源码** [`comm_block_dispatch.hpp` L496](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L496) · `Catccos::Comm::Block`

### 功能说明

把接收区的有效行复制到输出。若输出与对称缓冲区共用地址，则跳过相应复制。

### 函数原型

```cpp
void Complete(uint32_t actualRecvTokens, uint32_t aicoreIdx, uint32_t aicoreNum);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `actualRecvTokens` | `uint32_t` | 本卡实际接收的 Token 数。 |
| `aicoreIdx` | `uint32_t` | 参与本次分工的逻辑核号，从 0 开始。 |
| `aicoreNum` | `uint32_t` | 参与分工的逻辑核数，用作循环步长。 |

### 约束说明

跨卡数据写入完成后才能调用。`actualRecvTokens` 是本卡实际接收的总行数，所有参与核使用相同的行数。

### 调用示例

```cpp
// 结束跨卡同步后，各核取回本卡收到的 Token。
dispatch.Complete(actualRecvTokens, aicoreIdx, aicoreNum);
```

直接依赖　[路由分发调度](comm_block_scheduler_dispatch.md)

引用此文件　[分阶段路由分发](../kernel/ascend950_dispatch.md) · [直接路由分发](../kernel/ascend950_dispatch_direct.md)
