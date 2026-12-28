# BlockMmadSchedulerReduceScatterAllToAllV

[简体中文](../../../../zh/api/dgemm/block/block_scheduler_reducescatter_alltoallv.md)

> [Source](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Schedules block-level computation for Grouped MatMul AllToAllV on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products.

**Operators** Grouped MatMul AllToAllV · **Model** MoE

**Inheritance** `BlockMmadSchedulerReduceScatterAllToAllV<MoeConstraints_>` is a struct template with no explicit base class. By default, `DefaultMoeConstraints` limits expert and rank counts.

## API Index

| API | Description |
| --- | --- |
| [`BlockMmadSchedulerReduceScatterAllToAllV`](#blockmmadschedulerreducescatteralltoallv) | Computes communication rounds, input row offsets, and block counts per destination from per-expert token counts. |
| [`GetCommLoops`](#getcommloops) | Returns the number of communication rounds needed for the current problem. |
| [`UpdateCommContext`](#updatecommcontext) | Accumulates blocks processed in the previous round and partitions this round's output by destination and expert. |
| [`UpdateLocalExpertContext`](#updatelocalexpertcontext) | Switches local experts and recomputes the task range. |
| [`Begin`](#begin) | Gets the initial iterator position for this core. |
| [`GetBlockOffset`](#getblockoffset) | Updates the destination and block index within that rank from the iterator and returns the block origin and destination rank. |
| [`GetRemapperA`](#getremappera) | Builds the coordinate mapping for left matrix A. |
| [`GetRemapperC`](#getremapperc) | Builds the coordinate mapping for output matrix C. |
| [`RemapActualBlockShape`](#remapactualblockshape) | Takes the smaller of the full block size and the remaining extent for the current expert and destination in each dimension. |
| [`Iter::Next`](#iternext) | Advances to this core's next task. |
| [`Iter::End`](#iterend) | Checks whether this core has finished its tasks for the round. |
| [`RemapperA::operator()`](#remapperaoperator) | Maps the compute block to the local input matrix. |
| [`RemapperC::operator()`](#remappercoperator) | Maps the compute block to the destination rank's output region. |
| [`RemapperA::GetResidueShape`](#remapperagetresidueshape) | Returns the extents remaining from the current block origin. |

## Template Parameters

### [`BlockMmadSchedulerReduceScatterAllToAllV`](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L27)

```cpp
template <class MoeConstraints_ = DefaultMoeConstraints>
struct BlockMmadSchedulerReduceScatterAllToAllV;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `MoeConstraints_` | `class = DefaultMoeConstraints` | Limits for expert parallelism, tensor parallelism, and local expert count. |

## API Reference

### `BlockMmadSchedulerReduceScatterAllToAllV`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L80](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L80) · [L83](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L83)

### Description

Computes communication rounds, input row offsets, and block counts per destination from per-expert token counts.

### Declaration

```cpp
CATLASS_DEVICE BlockMmadSchedulerReduceScatterAllToAllV() = default;
CATLASS_DEVICE BlockMmadSchedulerReduceScatterAllToAllV(
    ProblemShape const& problemShape_, uint32_t blockPerCommInRank_,
    MatrixCoord const& blockShapeMN_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | Provides matrix dimensions N and K, expert distribution, and token counts per rank. |
| `blockPerCommInRank_` | `uint32_t` | Maximum matrix blocks per rank per round. Must be positive. |
| `blockShapeMN_` | `MatrixCoord const&` | Compute block `[M, N]` as two `uint32_t` values. Each block spans the full K dimension. |

### Constraints

Tile sizes and communication granularity per round must be positive. Expert and rank counts must stay within `MoeConstraints_` limits.

### Example

```cpp
// Assign expert output tasks by block count per rank per round.
using Scheduler = Catccos::DGemm::Block::BlockMmadSchedulerReduceScatterAllToAllV<>;
Scheduler scheduler(problemShape, blockPerCommInRank, blockShapeMN);
```

### `GetCommLoops`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L124](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L124)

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

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L127](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L127)

### Description

Accumulates blocks processed in the previous round and partitions this round's output by destination and expert.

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

### `UpdateLocalExpertContext`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L150](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L150)

### Description

Switches local experts and recomputes the task range.

### Declaration

```cpp
CATLASS_DEVICE void UpdateLocalExpertContext(uint32_t localExpertIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `localExpertIdx` | `uint32_t` | Zero-based local expert ID. |

### Constraints

Update the communication round first. `localExpertIdx` must be below the local expert count.

### Example

```cpp
// Select the local expert for computation in this round.
scheduler.UpdateLocalExpertContext(localExpertIdx);
```

### `Begin`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L189](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L189)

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

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L197](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L197)

### Description

Updates the destination and block index within that rank from the iterator and returns the block origin and destination rank.

Returns `[m, n, k, rank]` as four `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE DistGemmCoord GetBlockOffset(Iter const& iter);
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

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L228](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L228)

### Description

Builds the coordinate mapping for left matrix A.

### Declaration

```cpp
CATLASS_DEVICE const RemapperA GetRemapperA(uint32_t commIdx, uint32_t localExpertIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |
| `localExpertIdx` | `uint32_t` | Zero-based local expert ID. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Get the coordinate mapping for input A this round.
auto remapperA = scheduler.GetRemapperA(commIdx, localExpertIdx);
```

### `GetRemapperC`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L250](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L250)

### Description

Builds the coordinate mapping for output matrix C.

### Declaration

```cpp
CATLASS_DEVICE const RemapperC GetRemapperC(uint32_t commIdx, uint32_t localExpertIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |
| `localExpertIdx` | `uint32_t` | Zero-based local expert ID. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Get the coordinate mapping for result C this round.
auto remapperC = scheduler.GetRemapperC(commIdx, localExpertIdx);
```

### `RemapActualBlockShape`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L256](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L256)

### Description

Takes the smaller of the full block size and the remaining extent for the current expert and destination in each dimension.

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
| `remapperC` | `RemapperC const&` | Reserved for scheduler interface compatibility. This implementation clips only to A's remaining extents. |

### Constraints

Both mappers must use the same round and expert. The offset and mappers must refer to the same block.

### Example

```cpp
// Clip the current block to readable input and writable output extents.
auto actual = scheduler.RemapActualBlockShape(blockOffset, remapperA, remapperC);
```

### `Iter::Next`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L176](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L176)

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

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L179](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L179)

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

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L214](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L214)

### Description

For `blockOffset = [m, n, k, rank]`, returns `[m + tokenOffset, k]`. `tokenOffset` is the input starting row for the current expert and destination.

### Declaration

```cpp
CATLASS_DEVICE MatrixCoord operator()(DistGemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `DistGemmCoord const&` | `[m, n, k, rank]`, four `uint32_t` values. Current block origin with the destination rank last. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Convert the compute block offset to coordinates in input A.
auto coordA = remapperA(blockOffset);
```

### `RemapperC::operator()`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L240](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L240)

### Description

Call `GetBlockOffset` first to update the block index within the rank. Uses `blockOffset.rank()` as the destination and returns `[block index within rank × block rows + expert starting row this round, 0, destination rank]`.

### Declaration

```cpp
CATLASS_DEVICE DistMatrixCoord operator()(DistGemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `DistGemmCoord const&` | `[m, n, k, rank]`, four `uint32_t` values. Current block origin with the destination rank last. |

### Constraints

Update the communication round and expert context first. The mapper references the scheduler. Use it only within this context.

### Example

```cpp
// Convert the compute block offset to coordinates in output C.
auto coordC = remapperC(blockOffset);
```

### `RemapperA::GetResidueShape`

**Source** [`block_scheduler_reducescatter_alltoallv.hpp` L221](../../../../../include/catccos/dgemm/block/block_scheduler_reducescatter_alltoallv.hpp#L221)

### Description

Subtracts each `blockOffset` component from the corresponding MatMul dimension `[M, N, K]` and clamps negative results to 0.

### Declaration

```cpp
CATLASS_DEVICE GemmCoord GetResidueShape(GemmCoord const& blockOffset) const;
```

### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `blockOffset` | `DistGemmCoord const&` | `[m, n, k, rank]`, four `uint32_t` values. Current block origin with the destination rank last. |

### Constraints

Pass the current compute block origin. For the actual transfer, take the smaller of the remaining extent and block size per dimension.

### Example

```cpp
// Compute remaining rows, columns, and K length from this block.
auto remain = remapperA.GetResidueShape(blockOffset);
```

## Examples and Source Code

- [`ascend950_fp4_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README_en.md) · [`ascend950_fp4_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/ascend950_fp4_mx_grouped_matmul_alltoallv_device.h)
- [`ascend950_fp8_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README_en.md) · [`ascend950_fp8_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/ascend950_fp8_mx_grouped_matmul_alltoallv_device.h)
- [`ascend950_grouped_matmul_alltoallv`](../../../../../examples/ascend950_grouped_matmul_alltoallv/README_en.md) · [`ascend950_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_grouped_matmul_alltoallv/ascend950_grouped_matmul_alltoallv_device.h)
- [`grouped_matmul_alltoallv`](../../../../../examples/grouped_matmul_alltoallv/README_en.md) · [`grouped_matmul_alltoallv_device.h`](../../../../../examples/grouped_matmul_alltoallv/grouped_matmul_alltoallv_device.h)
- [`grouped_matmul_alltoallv_tla`](../../../../../examples/grouped_matmul_alltoallv_tla/README_en.md) · [`grouped_matmul_alltoallv_tla_device.h`](../../../../../examples/grouped_matmul_alltoallv_tla/grouped_matmul_alltoallv_tla_device.h)

Direct dependencies · [Expert parallel problem shape](../alltoallv_allgather_problem_shape.md)
