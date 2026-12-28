# BlockMmadSchedulerAllToAllVAllGather

[简体中文](../../../../zh/api/dgemm/block/block_scheduler_alltoallv_allgather.md)

> [Source](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Schedules block-level computation for AllToAllV Grouped MatMul on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products.

**Operators** AllToAllV Grouped MatMul · **Model** MoE

**Inheritance** `BlockMmadSchedulerAllToAllVAllGather<MoeConstraints_>` is a struct template with no explicit base class. By default, `DefaultMoeConstraints` limits expert and rank counts.

## API Index

| API | Description |
| --- | --- |
| [`BlockMmadSchedulerAllToAllVAllGather`](#blockmmadscheduleralltoallvallgather) | Computes communication rounds and output row offsets from per-expert token counts. |
| [`GetCommLoops`](#getcommloops) | Returns the number of communication rounds needed for the current problem. |
| [`UpdateCommContext`](#updatecommcontext) | Accumulates tokens processed in the previous round and partitions this round's input by source and expert. |
| [`UpdateMmadContext`](#updatemmadcontext) | Updates the MatMul range by local expert and source rank. |
| [`Begin`](#begin) | Gets the initial iterator position for this core. |
| [`GetBlockOffset`](#getblockoffset) | Computes the block origin from the current iterator position. |
| [`GetRemapperA`](#getremappera) | Builds the coordinate mapping for left matrix A. |
| [`GetRemapperC`](#getremapperc) | Builds the coordinate mapping for output matrix C. |
| [`RemapActualBlockShape`](#remapactualblockshape) | Computes the block size within both source and destination bounds. |
| [`Iter::Next`](#iternext) | Advances to this core's next task. |
| [`Iter::End`](#iterend) | Checks whether this core has finished its tasks for the round. |
| [`RemapperA::operator()`](#remapperaoperator) | Maps the compute block to the source rank's input slice. |
| [`RemapperC::operator()`](#remappercoperator) | Maps the compute block to the local output matrix. |
| [`RemapperA::GetResidueShape`](#remapperagetresidueshape) | Returns the extents remaining from the current block origin. |
| [`RemapperC::GetResidueShape`](#remappercgetresidueshape) | Returns the extents remaining from the current block origin. |

## Template Parameters

### [`BlockMmadSchedulerAllToAllVAllGather`](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L27)

```cpp
template <class MoeConstraints_ = DefaultMoeConstraints>
struct BlockMmadSchedulerAllToAllVAllGather;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `MoeConstraints_` | `class = DefaultMoeConstraints` | Limits for expert parallelism, tensor parallelism, and local expert count. |

## API Reference

### `BlockMmadSchedulerAllToAllVAllGather`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L55](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L55) · [L58](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L58)

### Description

Computes communication rounds and output row offsets from per-expert token counts.

### Declaration

```cpp
CATLASS_DEVICE BlockMmadSchedulerAllToAllVAllGather() = default;
CATLASS_DEVICE BlockMmadSchedulerAllToAllVAllGather(
    ProblemShape const& problemShape_, uint32_t commShapeM_, MatrixCoord const& blockShapeMN_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | Provides matrix dimensions N and K, expert distribution, and token counts per rank. |
| `commShapeM_` | `uint32_t` | Maximum tokens exchanged per peer per round. Must be positive. |
| `blockShapeMN_` | `MatrixCoord const&` | Compute block `[M, N]` as two `uint32_t` values. Each block spans the full K dimension. |

### Constraints

Tile sizes and communication granularity per round must be positive. Expert and rank counts must stay within `MoeConstraints_` limits.

### Example

```cpp
// Determine expert input tasks from the rows received per round.
using Scheduler = Catccos::DGemm::Block::BlockMmadSchedulerAllToAllVAllGather<>;
Scheduler scheduler(problemShape, commShapeM, blockShapeMN);
```

### `GetCommLoops`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L93](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L93)

### Description

Returns the number of communication rounds needed for the current problem.

### Declaration

```cpp
CATLASS_DEVICE uint32_t GetCommLoops() const;
```

### Parameters

No explicit parameters.

### Constraints

Query after construction with a valid problem shape. Rounds start at 0.

### Example

```cpp
// Get the outer communication loop count.
auto rounds = scheduler.GetCommLoops();
```

### `UpdateCommContext`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L96](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L96)

### Description

Accumulates tokens processed in the previous round and partitions this round's input by source and expert.

### Declaration

```cpp
CATLASS_DEVICE void UpdateCommContext(uint32_t commIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

### Constraints

`commIdx` must be below `GetCommLoops()`. Reset the expert context after switching rounds.

### Example

```cpp
// Start a new communication round and update its token range.
scheduler.UpdateCommContext(commIdx);
```

### `UpdateMmadContext`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L117](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L117)

### Description

Updates the MatMul range by local expert and source rank.

### Declaration

```cpp
CATLASS_DEVICE void UpdateMmadContext(uint32_t localExpertIdx, uint32_t srcRankIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `localExpertIdx` | `uint32_t` | Zero-based local expert ID. |
| `srcRankIdx` | `uint32_t` | Zero-based rank sending the current input slice. |

### Constraints

Update the communication round first. Expert and source rank IDs start at 0.

### Example

```cpp
// Select this round's data from the specified source for the current expert.
scheduler.UpdateMmadContext(localExpertIdx, srcRankIdx);
```

### `Begin`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L146](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L146)

### Description

Returns the current core's iterator. The first task ID starts at `AscendC::GetBlockIdx()`. Check `End()` before each task and call `Next()` afterward.

### Declaration

```cpp
CATLASS_DEVICE Iter Begin();
```

### Parameters

No explicit parameters.

### Constraints

Select the round and expert first. The core may have no task. Check `End()` before fetching coordinates.

### Example

```cpp
// Initialize the task iterator for this core.
auto iter = scheduler.Begin();
```

### `GetBlockOffset`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L154](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L154)

### Description

Computes the block origin from the current iterator position.

Returns `[m, n, k]` as three `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE GemmCoord GetBlockOffset(Iter const& iter) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `iter` | `Iter const&` | Current position returned by the scheduler. Advance in the same scheduler's order. |

### Constraints

Get the origin only when `iter.End()` returns `false`.

### Example

```cpp
// Convert this core's current task ID to starting offsets in each dimension.
auto blockOffset = scheduler.GetBlockOffset(iter);
```

### `GetRemapperA`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L182](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L182)

### Description

Builds the coordinate mapping for left matrix A.

### Declaration

```cpp
CATLASS_DEVICE const RemapperA GetRemapperA(
    uint32_t commIdx, uint32_t localExpertIdx, uint32_t srcRankIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |
| `localExpertIdx` | `uint32_t` | Zero-based local expert ID. |
| `srcRankIdx` | `uint32_t` | Zero-based rank sending the current input slice. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Get the coordinate mapping for input A this round.
auto remapperA = scheduler.GetRemapperA(commIdx, localExpertIdx, srcRankIdx);
```

### `GetRemapperC`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L210](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L210)

### Description

Builds the coordinate mapping for output matrix C.

### Declaration

```cpp
CATLASS_DEVICE const RemapperC GetRemapperC(
    uint32_t commIdx, uint32_t localExpertIdx, uint32_t srcRankIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |
| `localExpertIdx` | `uint32_t` | Zero-based local expert ID. |
| `srcRankIdx` | `uint32_t` | Zero-based rank sending the current input slice. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Get the coordinate mapping for result C this round.
auto remapperC = scheduler.GetRemapperC(commIdx, localExpertIdx, srcRankIdx);
```

### `RemapActualBlockShape`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L216](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L216)

### Description

Computes the block size within both source and destination bounds.

Returns `[m, n, k]` as three `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE GemmCoord RemapActualBlockShape(
    GemmCoord const& blockOffset, RemapperA const& remapperA, RemapperC const& remapperC) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Block origin in elements, using the appropriate input or output coordinates. |
| `remapperA` | `RemapperA const&` | Coordinate mapping of A for computing this block's remaining extents. |
| `remapperC` | `RemapperC const&` | Coordinate mapping of C for computing this block's remaining extents. |

### Constraints

Both mappers must use the same round and expert. The offset and mappers must refer to the same block.

### Example

```cpp
// Clip the current block to readable input and writable output extents.
auto actual = scheduler.RemapActualBlockShape(blockOffset, remapperA, remapperC);
```

### `Iter::Next`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L133](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L133)

### Description

Adds `AscendC::GetBlockNum()` to `taskIdx` to reach this core's next task.

### Declaration

```cpp
CATLASS_DEVICE void Next();
```

### Parameters

No explicit parameters.

### Constraints

Advances by `AscendC::GetBlockNum()`. Call once after each valid task.

### Example

```cpp
// Advance to this core's next task.
iter.Next();
```

### `Iter::End`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L136](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L136)

### Description

When `taskIdx >= coreLoops`, returns `true` and saves `taskIdx - coreLoops` as the next starting point for `Begin()`. Otherwise returns `false`.

### Declaration

```cpp
CATLASS_DEVICE bool End();
```

### Parameters

No explicit parameters.

### Constraints

Reaching the end updates the scheduler's starting task ID for the next group. Keep the final loop check.

### Example

```cpp
// Compute offsets only for unfinished tasks on this core.
for (auto iter = scheduler.Begin(); !iter.End(); iter.Next()) {
    auto offset = scheduler.GetBlockOffset(iter);
}
```

### `RemapperA::operator()`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L168](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L168)

### Description

For `blockOffset = [m, n, k]`, returns `[m + tokenOffset, k, srcRankIdx]`. `tokenOffset` is this expert's starting row in the current receive region.

### Declaration

```cpp
CATLASS_DEVICE DistMatrixCoord operator()(GemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Origin of this block along each dimension. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Convert the compute block offset to coordinates in input A.
auto coordA = remapperA(blockOffset);
```

### `RemapperC::operator()`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L195](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L195)

### Description

For `blockOffset = [m, n, k]`, returns `[m + outputOffset + inGroupOffset, n]`. The offsets give the output starting row for this expert and source rank, and the rows processed in earlier rounds, respectively.

### Declaration

```cpp
CATLASS_DEVICE MatrixCoord operator()(GemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Origin of this block along each dimension. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Convert the compute block offset to coordinates in output C.
auto coordC = remapperC(blockOffset);
```

### `RemapperA::GetResidueShape`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L175](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L175)

### Description

Subtracts each `blockOffset` component from the corresponding MatMul dimension `[M, N, K]` and clamps negative results to 0.

### Declaration

```cpp
CATLASS_DEVICE GemmCoord GetResidueShape(GemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Origin of this block along each dimension. |

### Constraints

Pass the current compute block origin. For the actual transfer, take the smaller of the remaining extent and block size per dimension.

### Example

```cpp
// Compute remaining rows, columns, and K length from this block.
auto remain = remapperA.GetResidueShape(blockOffset);
```

### `RemapperC::GetResidueShape`

**Source** [`block_scheduler_alltoallv_allgather.hpp` L203](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L203)

### Description

Subtracts each `blockOffset` component from the corresponding MatMul dimension `[M, N, K]` and clamps negative results to 0.

### Declaration

```cpp
CATLASS_DEVICE GemmCoord GetResidueShape(GemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Origin of this block along each dimension. |

### Constraints

Pass the current compute block origin. For the actual transfer, take the smaller of the remaining extent and block size per dimension.

### Example

```cpp
// Compute remaining rows, columns, and K length from this block.
auto remain = remapperC.GetResidueShape(blockOffset);
```

## Examples and Source Code

- [`alltoallv_grouped_matmul`](../../../../../examples/alltoallv_grouped_matmul/README_en.md) · [`alltoallv_grouped_matmul_device.h`](../../../../../examples/alltoallv_grouped_matmul/alltoallv_grouped_matmul_device.h)
- [`ascend950_alltoallv_grouped_matmul`](../../../../../examples/ascend950_alltoallv_grouped_matmul/README_en.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp8_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp8_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/ascend950_fp8_mx_alltoallv_grouped_matmul_device.h)

Direct dependencies · [Expert parallel problem shape](../alltoallv_allgather_problem_shape.md)
