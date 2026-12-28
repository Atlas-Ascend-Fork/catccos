# CommBlockDispatch

[简体中文](../../../../zh/api/comm/block/comm_block_dispatch.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Distributes tokens at the block level for Dispatch on Ascend 950PR&950DT series products.

**Operators** Dispatch · **Model** MoE

**Inheritance** `CommBlockDispatch` is a class template. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlockDispatch`](#commblockdispatch) | Initializes token dispatch and allocates the routing tables and copy buffers. |
| [`InitBlockLoop`](#initblockloop) | Initializes synchronization events for transfers before the block loop. |
| [`FinalizeBlockLoop`](#finalizeblockloop) | Finishes the block loop so subsequent operations can reuse core resources. |
| [`InitRouting`](#initrouting) | Builds [RoutingLists](comm_block_scheduler_dispatch.md#api-reference) from send counts and receive prefix sums, recording segment offsets and destination order. |
| [`RepackToStage`](#repacktostage) | Groups tokens and routing metadata by destination rank and writes them to the staging region. |
| [`SendDirect`](#senddirect) | Gathers selected tokens and routing data in UB and writes them directly to the peer's receive region, bypassing GM staging. |
| [`CommBlockDispatch::operator()`](#commblockdispatchoperator) | Copies one field in 2D tiles. Source and destination must be row-major with matching element types. |
| [`Complete`](#complete) | Copies valid rows from the receive region to the output. Skips copies where the output and symmetric buffer share an address. |

## Template Parameters

```cpp
template <
    class DispatchPolicy_, class ElementToken_, class ElementScale_, class ElementTopkIdx_, class ElementTopkW_,
    class ElementIdx_, template <class> class TileRemoteCopy_, class CopyGmToUb_, class CopyUbToGm_, class TileSwizzle_,
    uint32_t MAX_RANKS_ = 1024, uint32_t MAX_TOPK_ = 128>
class CommBlockDispatch;
```

### [`CommBlockDispatch`](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L43)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | Policy type selecting the architecture, pipeline depth, and specialization. |
| `ElementToken_` | `class` | Element type of each feature in a routed token. |
| `ElementScale_` | `class` | Scale type per token. Scales are transferred only for `float8_e4m3_t` or `int8_t` tokens. |
| `ElementTopkIdx_` | `class` | Top-K expert IDs for each token, either `int32_t` or `int64_t`. |
| `ElementTopkW_` | `class` | Type of each token's Top-K routing weights. |
| `ElementIdx_` | `class` | Original token row ID, either `int32_t` or `int64_t`. |
| `TileRemoteCopy_` | `template <class> class` | Remote read or write implementation for one tile. Determines the transfer direction. |
| `CopyGmToUb_` | `class` | Tile type for copying input tokens from GM to local UB. |
| `CopyUbToGm_` | `class` | Tile type for writing data from UB back to GM. |
| `TileSwizzle_` | `class` | Tile traversal order within a block. |
| `MAX_RANKS_` | `uint32_t = 1024` | Maximum rank count supported by the allocated routing tables. |
| `MAX_TOPK_` | `uint32_t = 128` | Maximum number of experts per token. |

## Runtime Parameters

### [`Params`](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L100)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rankIdx` | `uint32_t = 0` | Zero-based local rank ID in the current communication group. |
| `rankSize` | `uint32_t = 0` | Total number of ranks (`RankSize`). |
| `groupSize` | `uint32_t = 1` | Number of consecutively numbered ranks in a communication group. |
| `numTokens` | `uint32_t = 0` | Total number of local input token rows. |
| `hidden` | `uint32_t = 0` | Valid feature count per token. |
| `numTopk` | `uint32_t = 0` | Number of experts selected per token. |
| `numExperts` | `uint32_t = 0` | Total number of experts. |
| `hasTopkWeights` | `bool = false` | Whether to transfer routing weights as well. |
| `ptrQuantScales` | `__gm__ ElementScale* = nullptr` | Address of the quantization scales for local input tokens. |
| `ptrRecvScales` | `__gm__ ElementScale* = nullptr` | Output address for scales of tokens received locally. |
| `stageScalesOffset` | `uint64_t = 0` | Byte offset of staged quantization scales from the symmetric memory base. |
| `recvScalesOffset` | `uint64_t = 0` | Byte offset of received quantization scales from the symmetric memory base. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Communication block size for this round. |
| `ptrSymmetric` | `GM_ADDR = nullptr` | Local base address of symmetric memory. |
| `recvXOffset` | `uint64_t = 0` | Byte offset of received token features from the symmetric memory base. |
| `recvTopkIdxOffset` | `uint64_t = 0` | Byte offset of received expert indices from the symmetric memory base. |
| `recvTopkWeightsOffset` | `uint64_t = 0` | Byte offset of received routing weights from the symmetric memory base. |
| `recvSrcIdxOffset` | `uint64_t = 0` | Byte offset of received original row IDs from the symmetric memory base. |
| `stageXOffset` | `uint64_t = 0` | Byte offset of staged token features from the symmetric memory base. |
| `stageTopkIdxOffset` | `uint64_t = 0` | Byte offset of staged expert indices from the symmetric memory base. |
| `stageTopkWeightsOffset` | `uint64_t = 0` | Byte offset of staged routing weights from the symmetric memory base. |
| `stageSrcIdxOffset` | `uint64_t = 0` | Byte offset of staged original row IDs from the symmetric memory base. |
| `ptrRecvX` | `__gm__ ElementToken* = nullptr` | Start address of token features in the receive region. |
| `ptrRecvTopkIdx` | `__gm__ ElementTopkIdx* = nullptr` | Start address of expert indices in the receive region. |
| `ptrRecvTopkWeights` | `__gm__ ElementTopkW* = nullptr` | Start address of routing weights in the receive region. |
| `ptrRecvSrcIdx` | `__gm__ ElementIdx* = nullptr` | Start address of original row IDs in the receive region. |

## API Reference

### `CommBlockDispatch`

**Source** [`comm_block_dispatch.hpp` L135](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L135) · `Catccos::Comm::Block`

### Description

Initializes token dispatch and allocates the routing tables and copy buffers.

### Declaration

```cpp
CommBlockDispatch(Catlass::Arch::Resource<ArchTag>& resource, Params const& params_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `params_` | `Params const&` | Configuration for this specialization. See Runtime Parameters for the fields. |

### Constraints

`rankSize` and `numTopk` must stay within the template limits. All fields, routing tables, and buffer slots must fit together in this core's UB.

### Example

```cpp
// Reserve space for data and routing tables on a Dispatch AIV core.
BlockDispatch dispatch(resource, params);
```

### `InitBlockLoop`

**Source** [`comm_block_dispatch.hpp` L187](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L187) · `Catccos::Comm::Block`

### Description

Initializes synchronization events for transfers before the block loop.

### Declaration

```cpp
void InitBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

Call once before this core's block loop and pair with `FinalizeBlockLoop`.

### Example

```cpp
// Set up pipeline events before this core uses its first UB slot.
dispatch.InitBlockLoop();
```

### `FinalizeBlockLoop`

**Source** [`comm_block_dispatch.hpp` L197](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L197) · `Catccos::Comm::Block`

### Description

Finishes the block loop so subsequent operations can reuse core resources.

### Declaration

```cpp
void FinalizeBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

Call after `InitBlockLoop`. This only drains the local core's copy pipeline. The caller handles cross-rank synchronization.

### Example

```cpp
// After the last block, wait until this core can reuse every UB slot.
dispatch.FinalizeBlockLoop();
```

### `InitRouting`

**Source** [`comm_block_dispatch.hpp` L208](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L208) · `Catccos::Comm::Block`

### Description

Builds [RoutingLists](comm_block_scheduler_dispatch.md#api-reference) from send counts and receive prefix sums, recording segment offsets and destination order.

### Declaration

```cpp
BlockCommSchedulerDispatch::RoutingLists InitRouting(ProblemShape const& problemShape);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape const&` | Logical problem shape for this schedule. Distributed shapes include the rank dimension. |

### Constraints

Routing counts and the prefix matrix must be ready. The return value references this object's UB tables. Do not overwrite them while in use.

### Example

```cpp
// Prepare send counts, send and receive offsets, and traversal order by destination.
auto routing = dispatch.InitRouting(problemShape);
```

### `RepackToStage`

**Source** [`comm_block_dispatch.hpp` L242](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L242) · `Catccos::Comm::Block`

### Description

Groups tokens and routing metadata by destination rank and writes them to the staging region.

### Declaration

```cpp
void RepackToStage(
    ProblemShape const& problemShape, AscendC::GlobalTensor<uint8_t> const& gmX,
    AscendC::GlobalTensor<ElementTopkIdx> const& gmTopkIdx, AscendC::GlobalTensor<ElementTopkW> const& gmTopkWeight,
    AscendC::GlobalTensor<uint8_t> const& gmIsTokenInRank);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape const&` | Logical problem shape for this schedule. Distributed shapes include the rank dimension. |
| `gmX` | `AscendC::GlobalTensor<uint8_t> const&` | Byte-addressable input token data with `hidden × sizeof(ElementToken)` bytes per row. |
| `gmTopkIdx` | `AscendC::GlobalTensor<ElementTopkIdx> const&` | Row-major expert ID table of shape `[numTokens, numTopk]`. |
| `gmTopkWeight` | `AscendC::GlobalTensor<ElementTopkW> const&` | Routing weights matching the expert IDs, read when `hasTopkWeights` is true. |
| `gmIsTokenInRank` | `AscendC::GlobalTensor<uint8_t> const&` | Routing mask of shape `[numTokens, RankSize]`. A nonzero entry sends the token to that rank. |

### Constraints

Call `InitRouting` first. Valid rows per destination in the mask must match the routing counts. Synchronize before reading another core's staged data.

### Example

```cpp
// For staged sends, group tokens by destination rank first.
dispatch.RepackToStage(problemShape, gmX, gmTopkIdx, gmTopkWeight, gmIsTokenInRank);
```

### `SendDirect`

**Source** [`comm_block_dispatch.hpp` L252](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L252) · `Catccos::Comm::Block`

### Description

Gathers selected tokens and routing data in UB and writes them directly to the peer's receive region, bypassing GM staging.

### Declaration

```cpp
void SendDirect(
    ProblemShape const& problemShape, AscendC::GlobalTensor<uint8_t> const& gmX,
    AscendC::GlobalTensor<ElementTopkIdx> const& gmTopkIdx, AscendC::GlobalTensor<ElementTopkW> const& gmTopkWeight,
    AscendC::GlobalTensor<uint8_t> const& gmIsTokenInRank);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape const&` | Logical problem shape for this schedule. Distributed shapes include the rank dimension. |
| `gmX` | `AscendC::GlobalTensor<uint8_t> const&` | Byte-addressable input token data with `hidden × sizeof(ElementToken)` bytes per row. |
| `gmTopkIdx` | `AscendC::GlobalTensor<ElementTopkIdx> const&` | Row-major expert ID table of shape `[numTokens, numTopk]`. |
| `gmTopkWeight` | `AscendC::GlobalTensor<ElementTopkW> const&` | Routing weights matching the expert IDs, read when `hasTopkWeights` is true. |
| `gmIsTokenInRank` | `AscendC::GlobalTensor<uint8_t> const&` | Routing mask of shape `[numTokens, RankSize]`. A nonzero entry sends the token to that rank. |

### Constraints

Call `InitRouting` first. Allocate receive regions using prefix offsets per source and keep them disjoint from inputs in flight.

### Example

```cpp
// Direct sends bypass GM staging and write to each destination's final receive region.
dispatch.SendDirect(problemShape, gmX, gmTopkIdx, gmTopkWeight, gmIsTokenInRank);
```

### `CommBlockDispatch::operator()`

**Source** [`comm_block_dispatch.hpp` L454](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L454) · `Catccos::Comm::Block`

### Description

Copies one field in 2D tiles. Source and destination must be row-major with matching element types.

### Declaration

```cpp
template <class ElementSrc, class LayoutSrc, class ElementDst, class LayoutDst>
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);
```

### Parameters

`ElementSrc` and `ElementDst` are the source and destination element types. `LayoutSrc` and `LayoutDst` are their layouts. All four are deduced from arguments.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | Start of the current block in the input tensor. |
| `layoutSrc` | `LayoutSrc const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | Start of the current block in the output tensor. |
| `layoutDst` | `LayoutDst const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `actualCommBlockShape` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `rankIdx` | `uint32_t` | Peer rank for this transfer. |

### Constraints

Both layouts must be `RowMajor` with identical element types. A zero dimension skips the transfer.

### Example

```cpp
// For staged sends, copy one field from the selected source block to the peer's receive block.
dispatch(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape, rankIdx);
```

### `Complete`

**Source** [`comm_block_dispatch.hpp` L496](../../../../../include/catccos/comm/block/comm_block_dispatch.hpp#L496) · `Catccos::Comm::Block`

### Description

Copies valid rows from the receive region to the output. Skips copies where the output and symmetric buffer share an address.

### Declaration

```cpp
void Complete(uint32_t actualRecvTokens, uint32_t aicoreIdx, uint32_t aicoreNum);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `actualRecvTokens` | `uint32_t` | Actual number of tokens received locally. |
| `aicoreIdx` | `uint32_t` | Zero-based logical ID of a participating core. |
| `aicoreNum` | `uint32_t` | Number of participating logical cores, used as the loop stride. |

### Constraints

Wait for cross-rank writes to complete. `actualRecvTokens` is the total number of rows received locally. All participating cores must use the same count.

### Example

```cpp
// After cross-rank synchronization, retrieve the tokens received locally.
dispatch.Complete(actualRecvTokens, aicoreIdx, aicoreNum);
```

Direct dependencies · [Dispatch scheduling](comm_block_scheduler_dispatch.md)

Referenced by · [Staged dispatch](../kernel/ascend950_dispatch.md) · [Direct dispatch](../kernel/ascend950_dispatch_direct.md)
