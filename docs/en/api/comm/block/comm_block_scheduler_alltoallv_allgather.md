# BlockCommSchedulerAllToAllVAllGather

[简体中文](../../../../zh/api/comm/block/comm_block_scheduler_alltoallv_allgather.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Schedules block-level communication for AllToAllV Grouped MatMul on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products.

**Operators** AllToAllV Grouped MatMul · **Model** MoE

**Inheritance** `BlockCommSchedulerAllToAllVAllGather` is a class template. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`BlockCommSchedulerAllToAllVAllGather`](#blockcommscheduleralltoallvallgather) | Computes send and receive ranges per rank and the communication rounds required from per-expert token counts. |
| [`GetCommLoops`](#getcommloops) | Returns the number of communication rounds needed for the current problem. |
| [`GetReceiveBlocks`](#getreceiveblocks) | Returns the blocks to receive from the specified source in this round. |
| [`GetActualReceiveAccum`](#getactualreceiveaccum) | Returns the total blocks to receive from all sources in this round. |
| [`GetCoreLoops`](#getcoreloops) | Returns the same task limit for every round. Clip the last block to valid rows. |
| [`Begin`](#begin) | Returns the task iterator for this round. |
| [`GetBlockOffset`](#getblockoffset) | Converts a task ID or iterator position to the current block's matrix offset. |
| [`GetRemapperSrc`](#getremappersrc) | Builds the coordinate mapping for the source matrix. |
| [`RemapActualBlockShape`](#remapactualblockshape) | Computes the block size within both source and destination bounds. |

## Template Parameters

```cpp
template <class MoeConstraints_ = DGemm::DefaultMoeConstraints>
struct BlockCommSchedulerAllToAllVAllGather;
```

### [`BlockCommSchedulerAllToAllVAllGather`](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L28)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `MoeConstraints_` | `class = DGemm::DefaultMoeConstraints` | Limits for expert parallelism, tensor parallelism, and local expert count. |

## API Reference

### `BlockCommSchedulerAllToAllVAllGather`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L49](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L49) · `Catccos::Comm::Block`

### Description

Computes send and receive ranges per rank and the communication rounds required from per-expert token counts.

### Declaration

```cpp
BlockCommSchedulerAllToAllVAllGather(
    ProblemShape const& problemShape_, uint32_t commShapeM_, MatrixCoord const& blockShape_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | Logical problem shape for this schedule. Distributed shapes include the rank dimension. |
| `commShapeM_` | `uint32_t` | Rows in this round's communication or receive window. |
| `blockShape_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |

### Constraints

`commShapeM` and both communication block dimensions must be positive. Expert and rank counts must fit `MoeConstraints_`.

### Example

```cpp
// Plan exchange batches from token counts per expert.
BlockCommScheduler scheduler(problemShape, commShapeM, blockShape);
```

### `GetCommLoops`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L79](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L79) · `Catccos::Comm::Block`

### Description

Returns the number of communication rounds needed for the current problem.

### Declaration

```cpp
uint32_t GetCommLoops() const;
```

### Parameters

No explicit parameters.

### Constraints

Takes the maximum of send rounds per destination and receive rounds per source. Returns 0 if both are empty.

### Example

```cpp
// Get the upper bound on this rank's variable-length exchange rounds.
auto rounds = scheduler.GetCommLoops();
```

### `GetReceiveBlocks`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L82](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L82) · `Catccos::Comm::Block`

### Description

Returns the blocks to receive from the specified source in this round.

### Declaration

```cpp
uint32_t GetReceiveBlocks(uint32_t commIdx, uint32_t srcRankIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |
| `srcRankIdx` | `uint32_t` | Zero-based source rank. |

### Constraints

`srcRankIdx` must be in the communication domain. Returns 0 after receiving all rows from that source.

### Example

```cpp
// Accumulate expected blocks from this source.
auto blocks = scheduler.GetReceiveBlocks(commIdx, srcRankIdx);
```

### `GetActualReceiveAccum`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L90](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L90) · `Catccos::Comm::Block`

### Description

Returns the total blocks to receive from all sources in this round.

### Declaration

```cpp
uint32_t GetActualReceiveAccum(uint32_t commIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

Counts only this round. Add counts across rounds for a cumulative total.

### Example

```cpp
// Set the synchronization core's wait target from valid blocks per source this round.
auto expected = scheduler.GetActualReceiveAccum(commIdx);
```

### `GetCoreLoops`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L100](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L100) · `Catccos::Comm::Block`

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

The limit assumes a full window. Call `RemapActualBlockShape` to exclude empty blocks before sending.

### Example

```cpp
// Get the candidate communication block count for this round.
auto tasks = scheduler.GetCoreLoops(commIdx);
```

### `Begin`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L118](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L118) · `Catccos::Comm::Block`

### Description

The returned [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L106) stores the task ID and iteration limit. Each `Next()` adds `GetBlockNum()` to the task ID. `End()` returns `true` for subcore 1 or when the ID reaches the limit.

### Declaration

```cpp
Iter Begin(uint32_t commIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

Only subcore 0 participates. Check `End()` before reading the current block.

### Example

```cpp
// AIV cores take tasks at fixed strides this round.
for (auto it = scheduler.Begin(commIdx); !it.End(); it.Next()) {
    auto offset = scheduler.GetBlockOffset(it);
}
```

### `GetBlockOffset`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L125](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L125) · `Catccos::Comm::Block`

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

Pass an iterator that has not reached the end of this round. The result includes row and column offsets and source and destination ranks.

### Example

```cpp
// Get the block origin in the communication region and the ranks for this task.
auto offset = scheduler.GetBlockOffset(it);
```

### `GetRemapperSrc`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L162](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L162) · `Catccos::Comm::Block`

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

The mapping references the scheduler and stores the current round. Keep the scheduler valid while using it.

### Example

```cpp
// Map a relative offset in the peer slice back to the local input.
auto remapperSrc = scheduler.GetRemapperSrc(commIdx);
auto src = remapperSrc(offset);
```

### `RemapActualBlockShape`

**Source** [`comm_block_scheduler_alltoallv_allgather.hpp` L165](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L165) · `Catccos::Comm::Block`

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

Use a block offset and source mapping from the same round. Skip tasks with any zero dimension.

### Example

```cpp
// Copy only rows with tokens remaining for the current destination.
auto shape = scheduler.RemapActualBlockShape(offset, remapperSrc);
```

## Examples and Source Code

- [`alltoallv_grouped_matmul`](../../../../../examples/alltoallv_grouped_matmul/README_en.md) · [`alltoallv_grouped_matmul_device.h`](../../../../../examples/alltoallv_grouped_matmul/alltoallv_grouped_matmul_device.h)
- [`ascend950_alltoallv_grouped_matmul`](../../../../../examples/ascend950_alltoallv_grouped_matmul/README_en.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp8_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp8_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/ascend950_fp8_mx_alltoallv_grouped_matmul_device.h)

Direct dependencies · [Expert parallel problem shape](../../dgemm/alltoallv_allgather_problem_shape.md)
