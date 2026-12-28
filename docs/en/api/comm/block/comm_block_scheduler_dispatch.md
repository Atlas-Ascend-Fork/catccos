# BlockCommSchedulerDispatch

[简体中文](../../../../zh/api/comm/block/comm_block_scheduler_dispatch.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Schedules block-level routing for Dispatch on Ascend 950PR&950DT series products.

**Operators** Dispatch · **Model** MoE

**Inheritance** `DispatchProblemShape` and `BlockCommSchedulerDispatch` are independent non-template structs. The latter's `ProblemShape` aliases the former. Neither has an explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`DispatchProblemShape`](#dispatchproblemshape) | Stores the local input shape, routing counts, and global prefix matrix. |
| [`DispatchProblemShape::m`](#dispatchproblemshapem) | Returns the local input token count M. |
| [`DispatchProblemShape::k`](#dispatchproblemshapek) | Returns the feature count K per token. |
| [`DispatchProblemShape::rankSize`](#dispatchproblemshaperanksize) | Returns the total rank count. |
| [`DispatchProblemShape::rankIdx`](#dispatchproblemshaperankidx) | Returns the local rank ID. |
| [`DispatchProblemShape::numTokensPerRank`](#dispatchproblemshapenumtokensperrank) | Queries the number of tokens sent to a destination. |
| [`DispatchProblemShape::rankPrefix`](#dispatchproblemshaperankprefix) | Returns the total tokens sent to `dstRankIdx` from ranks 0 through `srcRankIdx` inclusive. |
| [`BlockCommSchedulerDispatch::GetDestinationRank`](#blockcommschedulerdispatchgetdestinationrank) | Selects a destination from the local rank, grouping, and traversal order. |
| [`BlockCommSchedulerDispatch`](#blockcommschedulerdispatch) | Partitions tasks into rounds by destination and communication window. |
| [`BlockCommSchedulerDispatch::GetCommLoops`](#blockcommschedulerdispatchgetcommloops) | Returns the number of communication rounds needed for the current problem. |
| [`BlockCommSchedulerDispatch::GetCoreLoops`](#blockcommschedulerdispatchgetcoreloops) | Returns the same task limit for every round. Clip the last block to valid rows. |
| [`BlockCommSchedulerDispatch::GetDstRankIdx`](#blockcommschedulerdispatchgetdstrankidx) | Queries the destination rank for a task. |
| [`BlockCommSchedulerDispatch::Begin`](#blockcommschedulerdispatchbegin) | Returns the task iterator for this round. |
| [`BlockCommSchedulerDispatch::GetBlockOffset`](#blockcommschedulerdispatchgetblockoffset) | Converts a task ID or iterator position to the current block's matrix offset. |
| [`BlockCommSchedulerDispatch::GetRemapperSrc`](#blockcommschedulerdispatchgetremappersrc) | Builds the coordinate mapping for the source matrix. |
| [`BlockCommSchedulerDispatch::GetRemapperDst`](#blockcommschedulerdispatchgetremapperdst) | Builds the coordinate mapping for the destination matrix. |
| [`BlockCommSchedulerDispatch::RemapActualBlockShape`](#blockcommschedulerdispatchremapactualblockshape) | Computes the block size within both source and destination bounds. |

## API Reference

### `DispatchProblemShape`

**Source** [`comm_block_scheduler_dispatch.hpp` L38](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L38) · `Catccos::Comm::Block`

### Description

Stores the local input shape, routing counts, and global prefix matrix.

### Declaration

```cpp
DispatchProblemShape(
    UnderlyingProblemShape const originProblemShape, uint32_t rankSize, uint32_t rankIdx,
    GM_ADDR ptrNumTokensPerRank, GM_ADDR ptrRankPrefixMatrix);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `originProblemShape` | `UnderlyingProblemShape const` | `GemmCoord` holds `[M, N, K]` as three `uint32_t` values. Only M (token rows) and K (features per row) are read here. |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |
| `rankIdx` | `uint32_t` | Zero-based local rank ID in the current communication group. |
| `ptrNumTokensPerRank` | `GM_ADDR` | Local token counts per destination, an INT32 array of length RankSize. |
| `ptrRankPrefixMatrix` | `GM_ADDR` | Row-major INT32 prefix sum table of shape `[RankSize, RankSize]` indexed by source and destination. |

### Constraints

`rankIdx` must be below `rankSize`. Store counts and the prefix matrix as INT32 and keep them valid throughout scheduling.

### Example

```cpp
// Describe Dispatch input using local token counts and the global prefix matrix.
DispatchProblemShape problemShape(originProblemShape, rankSize, rankIdx, ptrNumTokensPerRank, ptrRankPrefixMatrix);
```

### `DispatchProblemShape::m`

**Source** [`comm_block_scheduler_dispatch.hpp` L49](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L49) · `Catccos::Comm::Block`

### Description

Returns the local input token count M.

### Declaration

```cpp
uint32_t m() const;
```

### Parameters

No explicit parameters.

### Constraints

Reads total input token rows. A token can go to multiple destinations. Count actual send rows per destination.

### Example

```cpp
// Determine how many local tokens to scan.
auto rows = problemShape.m();
```

### `DispatchProblemShape::k`

**Source** [`comm_block_scheduler_dispatch.hpp` L52](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L52) · `Catccos::Comm::Block`

### Description

Returns the feature count K per token.

### Declaration

```cpp
uint32_t k() const;
```

### Parameters

No explicit parameters.

### Constraints

Reads logical K. Include the token element size when computing bytes.

### Example

```cpp
// Create a communication block spanning all input columns.
auto columns = problemShape.k();
```

### `DispatchProblemShape::rankSize`

**Source** [`comm_block_scheduler_dispatch.hpp` L55](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L55) · `Catccos::Comm::Block`

### Description

Returns the total rank count.

### Declaration

```cpp
uint32_t rankSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Counts the entire communication domain, including the local rank.

### Example

```cpp
// Allocate a row count table indexed by destination.
auto destinations = problemShape.rankSize();
```

### `DispatchProblemShape::rankIdx`

**Source** [`comm_block_scheduler_dispatch.hpp` L58](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L58) · `Catccos::Comm::Block`

### Description

Returns the local rank ID.

### Declaration

```cpp
uint32_t rankIdx() const;
```

### Parameters

No explicit parameters.

### Constraints

Zero-based local rank within this communication domain.

### Example

```cpp
// Select the prefix matrix row for the local sender.
auto source = problemShape.rankIdx();
```

### `DispatchProblemShape::numTokensPerRank`

**Source** [`comm_block_scheduler_dispatch.hpp` L62](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L62) · `Catccos::Comm::Block`

### Description

Queries the number of tokens sent to a destination.

### Declaration

```cpp
uint32_t numTokensPerRank(uint32_t dstRankIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `dstRankIdx` | `uint32_t` | Zero-based destination rank. |

### Constraints

`dstRankIdx` must be below the rank count. Prepare the count array with nonnegative entries.

### Example

```cpp
// Get the staged row count for this destination.
auto rows = problemShape.numTokensPerRank(dstRankIdx);
```

### `DispatchProblemShape::rankPrefix`

**Source** [`comm_block_scheduler_dispatch.hpp` L69](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L69) · `Catccos::Comm::Block`

### Description

Returns cumulative rows sent to `dstRankIdx` through source `srcRankIdx` inclusive.

### Declaration

```cpp
uint32_t rankPrefix(uint32_t srcRankIdx, uint32_t dstRankIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `srcRankIdx` | `uint32_t` | Zero-based source rank. |
| `dstRankIdx` | `uint32_t` | Zero-based destination rank. |

### Constraints

Both rank IDs must be below `rankSize`. Source `s` occupies `[begin, rankPrefix(s, d))` at destination `d`. Use the previous source's cumulative count as `begin`, or 0 for the first source.

### Example

```cpp
// Locate the local write region after rows occupied by earlier sources.
auto begin = rankIdx == 0 ? 0 : problemShape.rankPrefix(rankIdx - 1, dstRankIdx);
```

### `BlockCommSchedulerDispatch::GetDestinationRank`

**Source** [`comm_block_scheduler_dispatch.hpp` L110](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L110) · `Catccos::Comm::Block`

### Description

Selects a destination from the local rank, grouping, and traversal order.

### Declaration

```cpp
static uint32_t GetDestinationRank(
    uint32_t rankSize, uint32_t rankIdx, uint32_t groupSize, uint32_t destinationStep);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |
| `rankIdx` | `uint32_t` | Zero-based local rank ID in the current communication group. |
| `groupSize` | `uint32_t` | Consecutive ranks per scheduling group. Values of 0 or greater than RankSize use RankSize. |
| `destinationStep` | `uint32_t` | Destination traversal index in `[0, RankSize)`. |

### Constraints

`rankSize` must be positive. Steps range from 0 to `rankSize - 1`. A group size of 0 groups all ranks together.

### Example

```cpp
// Precompute the destination for the specified step.
auto peer = BlockCommSchedulerDispatch::GetDestinationRank(rankSize, rankIdx, groupSize, step);
```

### `BlockCommSchedulerDispatch`

**Source** [`comm_block_scheduler_dispatch.hpp` L197](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L197) · `Catccos::Comm::Block`

### Description

[RoutingLists](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L176) is built in UB by [InitRouting](comm_block_dispatch.md#api-reference). For each destination, `inputSplitList` stores the send row count, `inputOffsetList` the starting staging row, and `outputOffsetList` the starting peer receive row. `dstOrder` maps traversal indices to destination ranks.

### Declaration

```cpp
BlockCommSchedulerDispatch(
    ProblemShape const& problemShape_, uint32_t commShapeM_, MatrixCoord const& blockShape_,
    RoutingLists const& routing_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | Logical problem shape for this schedule. Distributed shapes include the rank dimension. |
| `commShapeM_` | `uint32_t` | Rows in this round's communication or receive window. |
| `blockShape_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `routing_` | `RoutingLists const&` | Routing task lists grouped by destination. |

### Constraints

`commShapeM` and both block dimensions must be positive. Keep the routing tables populated by `InitRouting` until sending completes.

### Example

```cpp
// Assign communication blocks by destination for each staged send round.
auto routing = dispatch.InitRouting(problemShape);
BlockCommSchedulerDispatch scheduler(problemShape, commShapeM, blockShape, routing);
```

### `BlockCommSchedulerDispatch::GetCommLoops`

**Source** [`comm_block_scheduler_dispatch.hpp` L213](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L213) · `Catccos::Comm::Block`

### Description

Returns the number of communication rounds needed for the current problem.

### Declaration

```cpp
uint32_t GetCommLoops() const;
```

### Parameters

No explicit parameters.

### Constraints

Takes the maximum rounds required across destinations on this rank, with a minimum of 1. Skip empty slices before copying.

### Example

```cpp
// Compute the local round count for staged Dispatch.
auto rounds = scheduler.GetCommLoops();
```

### `BlockCommSchedulerDispatch::GetCoreLoops`

**Source** [`comm_block_scheduler_dispatch.hpp` L216](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L216) · `Catccos::Comm::Block`

### Description

Returns the same task limit for every round. Clip the last block to valid rows.

### Declaration

```cpp
uint32_t GetCoreLoops(uint32_t commIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

The limit is independent of the round index. Clip the last round to each destination's actual row count.

### Example

```cpp
// Get this round's candidate task count.
auto tasks = scheduler.GetCoreLoops(commIdx);
```

### `BlockCommSchedulerDispatch::GetDstRankIdx`

**Source** [`comm_block_scheduler_dispatch.hpp` L224](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L224) · `Catccos::Comm::Block`

### Description

Queries the destination rank for a task.

### Declaration

```cpp
uint32_t GetDstRankIdx(uint32_t taskIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `taskIdx` | `uint32_t` | Current traversal index or task index to assign. |

### Constraints

`taskIdx` is a linear task ID within the current round. Initialize the routing order table first.

### Example

```cpp
// Select this block's destination in interleaved order.
auto dstRankIdx = scheduler.GetDstRankIdx(it.taskIdx);
```

### `BlockCommSchedulerDispatch::Begin`

**Source** [`comm_block_scheduler_dispatch.hpp` L241](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L241) · `Catccos::Comm::Block`

### Description

The returned [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L229) stores the task ID and iteration limit. Each `Next()` adds `GetBlockNum() × GetSubBlockNum()`. `End()` returns `true` at the round's task limit.

### Declaration

```cpp
Iter Begin(uint32_t commIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

All AIV subcores participate with stride `GetBlockNum() × GetSubBlockNum()`. Check `End()` first.

### Example

```cpp
// Each AIV core iterates over tasks at its own stride.
for (auto it = scheduler.Begin(commIdx); !it.End(); it.Next()) {
    auto offset = scheduler.GetBlockOffset(it);
}
```

### `BlockCommSchedulerDispatch::GetBlockOffset`

**Source** [`comm_block_scheduler_dispatch.hpp` L248](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L248) · `Catccos::Comm::Block`

### Description

Converts a task ID or iterator position to the current block's matrix offset.

### Declaration

```cpp
SymmMatrixCoord GetBlockOffset(Iter const& iter) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `iter` | `Iter const&` | Current position returned by the scheduler. Advance in the same scheduler's order. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

Pass a current-round iterator before its end. The offset excludes the destination's staging base.

### Example

```cpp
// Get the source, destination, and row and column offsets within the block.
auto offset = scheduler.GetBlockOffset(it);
```

### `BlockCommSchedulerDispatch::GetRemapperSrc`

**Source** [`comm_block_scheduler_dispatch.hpp` L304](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L304) · `Catccos::Comm::Block`

### Description

Builds the coordinate mapping for the source matrix.

### Declaration

```cpp
const RemapperSrc GetRemapperSrc(uint32_t commIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

Use only for staging regions ordered by destination. Pass the current round.

### Example

```cpp
// Locate the staged local data for this destination.
auto remapperSrc = scheduler.GetRemapperSrc(commIdx);
auto src = remapperSrc(offset);
```

### `BlockCommSchedulerDispatch::GetRemapperDst`

**Source** [`comm_block_scheduler_dispatch.hpp` L307](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L307) · `Catccos::Comm::Block`

### Description

Builds the coordinate mapping for the destination matrix.

### Declaration

```cpp
const RemapperDst GetRemapperDst(uint32_t commIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

Arrange the receive region in source order from the prefix matrix. Use the same round as the source mapping.

### Example

```cpp
// Locate the space reserved for this rank in the peer's receive region.
auto remapperDst = scheduler.GetRemapperDst(commIdx);
auto dst = remapperDst(offset);
```

### `BlockCommSchedulerDispatch::RemapActualBlockShape`

**Source** [`comm_block_scheduler_dispatch.hpp` L310](../../../../../include/catccos/comm/block/comm_block_scheduler_dispatch.hpp#L310) · `Catccos::Comm::Block`

### Description

Computes the block size within both source and destination bounds.

### Declaration

```cpp
MatrixCoord RemapActualBlockShape(SymmMatrixCoord const& blockOffset, RemapperSrc const& remapperSrc) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `SymmMatrixCoord const&` | `[row, column, local, remote]`, four `uint32_t` values. The first pair gives the block origin. The second gives local and peer ranks. |
| `remapperSrc` | `RemapperSrc const&` | Coordinate mapping specifying the slice origin and extents in the corresponding matrix. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

Clip to remaining rows and columns in this round's source slice. Skip empty blocks.

### Example

```cpp
// Send only this destination's remaining tokens in the last round.
auto actual = scheduler.RemapActualBlockShape(offset, remapperSrc);
```

Referenced by · [Token dispatch](comm_block_dispatch.md) · [Staged dispatch](../kernel/ascend950_dispatch.md)
