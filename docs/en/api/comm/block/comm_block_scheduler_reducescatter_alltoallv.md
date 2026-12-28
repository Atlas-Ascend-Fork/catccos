# BlockCommSchedulerReduceScatterAllToAllV

[简体中文](../../../../zh/api/comm/block/comm_block_scheduler_reducescatter_alltoallv.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Schedules block-level communication for Grouped MatMul AllToAllV on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products.

**Operators** Grouped MatMul AllToAllV · **Model** MoE

**Inheritance** `BlockCommSchedulerReduceScatterAllToAllV` is a class template. `Params` aliases `ParamsBase<IsDynamic>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`BlockCommSchedulerReduceScatterAllToAllV`](#blockcommschedulerreducescatteralltoallv) | Computes MatMul block counts from expert token counts and schedules reduction and variable-length exchange rounds. |
| [`GetCommLoops`](#getcommloops) | Returns the number of communication rounds needed for the current problem. |
| [`UpdateCommContext`](#updatecommcontext) | Sets the communication range and partitioning for this round. |
| [`UpdateLocalExpertContext`](#updatelocalexpertcontext) | Switches local experts and recomputes the task range. |
| [`GetActualReceiveAccum`](#getactualreceiveaccum) | Returns the number of ranks with data still to receive this round, where `outputSplitBlock[rankIdx] > commContext.commOffset`. |
| [`Begin`](#begin) | Returns the task iterator for this round. |
| [`GetBlockOffset`](#getblockoffset) | Converts a task ID or iterator position to the current block's matrix offset. |
| [`GetSwizzleBlockOffset`](#getswizzleblockoffset) | Gets the reordered communication block offset. |
| [`GetRemapperDst`](#getremapperdst) | Builds the coordinate mapping for the destination matrix. |
| [`RemapActualBlockShape`](#remapactualblockshape) | Computes the block size within both source and destination bounds. |

## Template Parameters

```cpp
template <
    class MoeConstraints_ = DGemm::DefaultMoeConstraints, bool IsDynamic_ = true, class CoreSplit_ = void,
    uint32_t SWIZZLE_DIRECTION_ = 0, bool IS_DETERMINISTIC_ = false>
struct BlockCommSchedulerReduceScatterAllToAllV;
```

### [`BlockCommSchedulerReduceScatterAllToAllV`](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L29)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `MoeConstraints_` | `class = DGemm::DefaultMoeConstraints` | Limits for expert parallelism, tensor parallelism, and local expert count. |
| `IsDynamic_` | `bool = true` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `CoreSplit_` | `class = void` | Static core split type. `ToCoord()` returns `[data cores, rank cores]` as two `uint32_t` values. |
| `SWIZZLE_DIRECTION_` | `uint32_t = 0` | Communication block traversal direction mapping task IDs to block coordinates. |
| `IS_DETERMINISTIC_` | `bool = false` | Whether to reduce in deterministic order. Requires `SWIZZLE_DIRECTION_ = 0` when enabled. |

## Runtime Parameters

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L91)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `coreSplit` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Core count along each dimension. |

## API Reference

### `BlockCommSchedulerReduceScatterAllToAllV`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L112](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L112) · `Catccos::CommEpilogue::Block`

### Description

Computes MatMul block counts from expert token counts and schedules reduction and variable-length exchange rounds.

### Declaration

```cpp
BlockCommSchedulerReduceScatterAllToAllV(
    ProblemShape const& problemShape_, uint32_t blockPerCommInRank_, uint32_t srcEpIdx_,
    MatrixCoord const& mmadBlockShape_, MatrixCoord const& commBlockShape_, MatrixCoord const& coreSplit_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | Logical problem shape for this schedule. Distributed shapes include the rank dimension. |
| `blockPerCommInRank_` | `uint32_t` | Maximum MatMul blocks per rank per round. Must be positive. |
| `srcEpIdx_` | `uint32_t` | Index in the source expert-parallel group. |
| `mmadBlockShape_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `commBlockShape_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `coreSplit_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Core count along each dimension. |

### Constraints

Blocks per round, block dimensions, and core split dimensions must be positive. Deterministic mode requires `SWIZZLE_DIRECTION_` to be 0.

### Example

```cpp
// Initialize reduction and variable-length exchange for one source EP path.
BlockCommScheduler scheduler(problemShape, blockPerCommInRank, srcEpIdx,
                             mmadBlockShape, commBlockShape, coreSplit);
```

### `GetCommLoops`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L168](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L168) · `Catccos::CommEpilogue::Block`

### Description

Returns the number of communication rounds needed for the current problem.

### Declaration

```cpp
uint32_t GetCommLoops() const;
```

### Parameters

No explicit parameters.

### Constraints

Counts MatMul output blocks. Do not substitute input token counts.

### Example

```cpp
// Get the round count for reduction and exchange.
auto rounds = scheduler.GetCommLoops();
```

### `UpdateCommContext`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L171](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L171) · `Catccos::CommEpilogue::Block`

### Description

Sets the communication range and partitioning for this round.

### Declaration

```cpp
void UpdateCommContext(uint32_t commIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

`commIdx` starts at 0. Update once per round before iterating blocks or reading receive counts.

### Example

```cpp
// Switch rounds and recompute remaining valid rows.
scheduler.UpdateCommContext(commIdx);
```

### `UpdateLocalExpertContext`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L181](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L181) · `Catccos::CommEpilogue::Block`

### Description

Switches local experts and recomputes the task range.

### Declaration

```cpp
void UpdateLocalExpertContext(MatrixCoord const& blockOffset);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Block origin in elements, using the appropriate input or output coordinates. |

### Constraints

Update in increasing MatMul block order. The internal expert cursor only advances. Skip empty blocks and out-of-range offsets first.

### Example

```cpp
// Find the local expert for the block to reduce.
scheduler.UpdateLocalExpertContext(offset);
```

### `GetActualReceiveAccum`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L195](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L195) · `Catccos::CommEpilogue::Block`

### Description

Returns the number of ranks with data still to receive this round, where `outputSplitBlock[rankIdx] > commContext.commOffset`.

### Declaration

```cpp
uint32_t GetActualReceiveAccum() const;
```

### Parameters

No explicit parameters.

### Constraints

Update the communication round first. This counts source ranks with data still to send.

### Example

```cpp
// Wait only for sources with data in this round.
auto activeSources = scheduler.GetActualReceiveAccum();
```

### `Begin`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L218](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L218) · `Catccos::CommEpilogue::Block`

### Description

The returned [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L206) stores the task ID and iteration limit. IDs start at 0. Each `Next()` adds 1. `End()` returns `true` at the round's task limit.

### Declaration

```cpp
Iter Begin() const;
```

### Parameters

No explicit parameters.

### Constraints

Tasks start at 0 and may include padding. Check for the end of iteration first.

### Example

```cpp
// Start at this round's first candidate block.
auto it = scheduler.Begin();
```

### `GetBlockOffset`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L221](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L221) · `Catccos::CommEpilogue::Block`

### Description

Converts a task ID or iterator position to the current block's matrix offset.

### Declaration

```cpp
MatrixCoord GetBlockOffset(Iter const& iter) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `iter` | `Iter const&` | Current position returned by the scheduler. Advance in the same scheduler's order. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

Pass an iterator before its end. This method uses linear order. For traversal by core split, use `GetSwizzleBlockOffset`.

### Example

```cpp
// Traverse row and column blocks sequentially.
auto offset = scheduler.GetBlockOffset(it);
```

### `GetSwizzleBlockOffset`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L230](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L230) · `Catccos::CommEpilogue::Block`

### Description

Gets the reordered communication block offset.

### Declaration

```cpp
MatrixCoord GetSwizzleBlockOffset(Iter const& iter) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `iter` | `Iter const&` | Current position returned by the scheduler. Advance in the same scheduler's order. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

In deterministic mode, exclude padding blocks with offset `[UINT_MAX, UINT_MAX]`.

### Example

```cpp
// Compute the block origin using the core split direction.
auto offset = scheduler.GetSwizzleBlockOffset(it);
```

### `GetRemapperDst`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L278](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L278) · `Catccos::CommEpilogue::Block`

### Description

Builds the coordinate mapping for the destination matrix.

### Declaration

```cpp
RemapperDst GetRemapperDst();
```

### Parameters

No explicit parameters.

### Constraints

The mapper references the scheduler. Update the current expert context before mapping offsets.

### Example

```cpp
// Map the block offset within an expert to the destination matrix.
auto remapperDst = scheduler.GetRemapperDst();
scheduler.UpdateLocalExpertContext(offset);
auto dst = remapperDst(offset);
```

### `RemapActualBlockShape`

**Source** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L281](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L281) · `Catccos::CommEpilogue::Block`

### Description

Computes the block size within both source and destination bounds.

### Declaration

```cpp
MatrixCoord RemapActualBlockShape(MatrixCoord const& blockOffset, RemapperDst& remapperDst) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Block origin in elements, using the appropriate input or output coordinates. |
| `remapperDst` | `RemapperDst&` | Coordinate mapping specifying the slice origin and extents in the corresponding matrix. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

Clip to the remaining communication window. Update the communication context first and use the same scheduler's destination mapping.

### Example

```cpp
// Limit the last round to the remaining rows.
auto shape = scheduler.RemapActualBlockShape(offset, remapperDst);
```

## Examples and Source Code

- [`ascend950_fp4_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README_en.md) · [`ascend950_fp4_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/ascend950_fp4_mx_grouped_matmul_alltoallv_device.h)
- [`ascend950_fp8_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README_en.md) · [`ascend950_fp8_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/ascend950_fp8_mx_grouped_matmul_alltoallv_device.h)
- [`ascend950_grouped_matmul_alltoallv`](../../../../../examples/ascend950_grouped_matmul_alltoallv/README_en.md) · [`ascend950_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_grouped_matmul_alltoallv/ascend950_grouped_matmul_alltoallv_device.h)
- [`grouped_matmul_alltoallv`](../../../../../examples/grouped_matmul_alltoallv/README_en.md) · [`grouped_matmul_alltoallv_device.h`](../../../../../examples/grouped_matmul_alltoallv/grouped_matmul_alltoallv_device.h)
- [`grouped_matmul_alltoallv_tla`](../../../../../examples/grouped_matmul_alltoallv_tla/README_en.md) · [`grouped_matmul_alltoallv_tla_device.h`](../../../../../examples/grouped_matmul_alltoallv_tla/grouped_matmul_alltoallv_tla_device.h)

Direct dependencies · [Expert parallel problem shape](../../dgemm/alltoallv_allgather_problem_shape.md)
