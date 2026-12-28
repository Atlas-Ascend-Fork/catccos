# BlockCommSchedulerReduceScatter

[简体中文](../../../../zh/api/comm/block/comm_block_scheduler_reduce_scatter.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that assigns reduce-scatter tasks and computes output offsets.

**Operators** MatMul ReduceScatter, MatMul AllToAll · **Model** Dense

**Inheritance** `BlockCommSchedulerReduceScatter` is a class template. `Params` aliases `ParamsBase<IsDynamic>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`BlockCommSchedulerReduceScatter`](#blockcommschedulerreducescatter) | Plans reduce-scatter tasks by round from MatMul blocks, communication blocks, and core partitioning. |
| [`GetRealCores`](#getrealcores) | Computes the number of cores participating in communication. |
| [`Begin`](#begin) | Returns the task iterator for this round. |
| [`GetCommLoops`](#getcommloops) | Returns the number of communication rounds needed for the current problem. |
| [`GetBlockOffset`](#getblockoffset) | Converts a task ID or iterator position to the current block's matrix offset. |
| [`GetRemapperDst`](#getremapperdst) | Builds the coordinate mapping for the destination matrix. |
| [`RemapActualBlockShape`](#remapactualblockshape) | Computes the block size within both source and destination bounds. |

## Template Parameters

```cpp
template <
    bool IsDynamic_, class CoreSplit_, uint32_t SWIZZLE_DIRECTION_ = 0, bool IS_DETERMINISTIC_ = false,
    uint32_t MMAD_SWIZZLE_OFFSET_ = 1, uint32_t MMAD_SWIZZLE_DIRECTION_ = 0>
struct BlockCommSchedulerReduceScatter;
```

### [`BlockCommSchedulerReduceScatter`](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L28)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `CoreSplit_` | `class` | Static core split type. `ToCoord()` returns `[data cores, rank cores]` as two `uint32_t` values. |
| `SWIZZLE_DIRECTION_` | `uint32_t = 0` | Communication block traversal direction mapping task IDs to block coordinates. |
| `IS_DETERMINISTIC_` | `bool = false` | Whether to reduce in deterministic order. Requires `SWIZZLE_DIRECTION_ = 0` when enabled. |
| `MMAD_SWIZZLE_OFFSET_` | `uint32_t = 1` | Blocks per traversal group. Affects matrix positions accessed by adjacent cores. |
| `MMAD_SWIZZLE_DIRECTION_` | `uint32_t = 0` | MatMul block traversal direction used to map reduction results to destination coordinates. |

## Runtime Parameters

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L88)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `coreSplit` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Core count along each dimension. |

## API Reference

### `BlockCommSchedulerReduceScatter`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L109](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L109) · `Catccos::Comm::Block`

### Description

Plans reduce-scatter tasks by round from MatMul blocks, communication blocks, and core partitioning.

### Declaration

```cpp
BlockCommSchedulerReduceScatter(
    MatrixCoord const& blockShapeInRank_, MatrixCoord const& coreSplit_, uint32_t const rankSize_,
    uint32_t const rankIdx_, uint32_t blockPerCommInRank_, MmadInfo const& mmadInfo_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShapeInRank_` | `MatrixCoord const&` | `[rows, columns]`, two `uint32_t` values. Per-rank communication block shape in elements. |
| `coreSplit_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Core count along each dimension. |
| `rankSize_` | `uint32_t const` | Total number of ranks (`RankSize`). |
| `rankIdx_` | `uint32_t const` | Zero-based local rank ID in the current communication group. |
| `blockPerCommInRank_` | `uint32_t` | Maximum MatMul blocks per rank per round. Must be positive. |
| `mmadInfo_` | `MmadInfo const&` | MatMul problem shape, compute block shape, and block counts along M and N. See [MmadInfo](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L43). |

### Constraints

Block dimensions, both core split dimensions, and `blockPerCommInRank` must be positive. Deterministic scheduling supports only `SWIZZLE_DIRECTION_ = 0`.

### Example

```cpp
// Schedule ReduceScatter on MatMul results by communication block and rank.
BlockCommScheduler scheduler(blockShapeInRank, coreSplit, rankSize, rankIdx, blockPerCommInRank, mmadInfo);
```

### `GetRealCores`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L126](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L126) · `Catccos::Comm::Block`

### Description

Computes the number of cores participating in communication.

### Declaration

```cpp
uint32_t GetRealCores() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns the product of both core split dimensions. `Begin` filters actual participants.

### Example

```cpp
// Get the core count used as this round's task stride.
auto workers = scheduler.GetRealCores();
```

### `Begin`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L141](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L141) · `Catccos::Comm::Block`

### Description

The returned [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L128) stores the task ID and iteration limit. Each `Next()` adds `GetRealCores()`. Only subcore 0 participates. `End()` returns `true` for nonparticipants and cores that have exhausted their tasks.

### Declaration

```cpp
Iter Begin(uint32_t commIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

Update the grid at the start of each round. Only subcore 0 on cores within the configured split receives tasks.

### Example

```cpp
// Locate this core's first block in round commIdx.
auto it = scheduler.Begin(commIdx);
```

### `GetCommLoops`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L160](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L160) · `Catccos::Comm::Block`

### Description

Returns the number of communication rounds needed for the current problem.

### Declaration

```cpp
uint32_t GetCommLoops() const;
```

### Parameters

No explicit parameters.

### Constraints

Round count depends on the MatMul output partitioning. Use the same round index for mapping and iteration.

### Example

```cpp
// Get the communication round count for all batches.
auto rounds = scheduler.GetCommLoops();
```

### `GetBlockOffset`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L163](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L163) · `Catccos::Comm::Block`

### Description

Converts a task ID or iterator position to the current block's matrix offset.

### Declaration

```cpp
SymmMatrixCoord GetBlockOffset(uint32_t taskIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `taskIdx` | `uint32_t` | Current traversal index or task index to assign. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

Call `Begin` first. Skip padding tasks that return `[UINT_MAX, UINT_MAX, rankIdx, rankSize]`.

### Example

```cpp
// Recover the peer and block origin from the task ID.
auto offset = scheduler.GetBlockOffset(it.taskIdx);
```

### `GetRemapperDst`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L218](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L218) · `Catccos::Comm::Block`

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

Create a mapping per round. Before processing each valid block, call `UpdateMmadContext` to update its MatMul position.

### Example

```cpp
// Locate the MatMul result's destination block in this communication window.
auto remapperDst = scheduler.GetRemapperDst(commIdx);
remapperDst.UpdateMmadContext(offset);
```

### `RemapActualBlockShape`

**Source** [`comm_block_scheduler_reduce_scatter.hpp` L221](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L221) · `Catccos::Comm::Block`

### Description

Computes the block size within both source and destination bounds.

### Declaration

```cpp
MatrixCoord RemapActualBlockShape(SymmMatrixCoord const& blockOffset, RemapperDst const& remapperDst) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `SymmMatrixCoord const&` | `[row, column, local, remote]`, four `uint32_t` values. The first pair gives the block origin. The second gives local and peer ranks. |
| `remapperDst` | `RemapperDst const&` | Coordinate mapping specifying the slice origin and extents in the corresponding matrix. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

Use a mapper updated by `UpdateMmadContext` for this block. Clip to both the communication window and MatMul output bounds.

### Example

```cpp
// Reduce only elements within the valid output.
remapperDst.UpdateMmadContext(offset);
auto actual = scheduler.RemapActualBlockShape(offset, remapperDst);
```

## Examples and Source Code

- [`ascend950_fp4_mx_matmul_reduce_scatter`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/README_en.md) · [`ascend950_fp4_mx_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/ascend950_fp4_mx_matmul_reduce_scatter_device.h)
- [`ascend950_matmul_alltoall`](../../../../../examples/ascend950_matmul_alltoall/README_en.md) · [`ascend950_matmul_alltoall_device.h`](../../../../../examples/ascend950_matmul_alltoall/ascend950_matmul_alltoall_device.h)
- [`ascend950_matmul_reduce_scatter`](../../../../../examples/ascend950_matmul_reduce_scatter/README_en.md) · [`ascend950_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_matmul_reduce_scatter/ascend950_matmul_reduce_scatter_device.h)
- [`ascend950_matmul_reduce_scatter_udma`](../../../../../examples/ascend950_matmul_reduce_scatter_udma/README_en.md) · [`ascend950_matmul_reduce_scatter_udma_device.h`](../../../../../examples/ascend950_matmul_reduce_scatter_udma/ascend950_matmul_reduce_scatter_udma_device.h)

See the [operator list](../../../operators.md) for more examples.
