# BlockCommSwizzle

[简体中文](../../../../zh/api/comm/block/comm_block_swizzle.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Selects the peer and data block from the core ID and round.

**Operators** AllGather MatMul, Quant AllGather · **Model** General

[View the matrix block traversal diagram](../../../design/swizzle.md)

## API Index

| API | Description |
| --- | --- |
| [`BlockCommSwizzle`](#blockcommswizzle) | Maps communication task IDs to destination ranks, block coordinates, and actual copy extents. |
| [`BlockSchedulerCopyGatherA`](#blockschedulercopygathera) | Indexes gather tasks for A by rank, row block, and column block. |

### BlockCommSwizzle · 12 member functions

| API | Description |
| --- | --- |
| [`ParamsBase<false>`](#blockcommswizzle-paramsbase-false) | Gets a fixed core split from the template type. |
| [`ParamsBase<false>::CoreSplit()`](#blockcommswizzle-paramsbase-false-coresplit) | Reads the static core split. |
| [`ParamsBase<true>`](#blockcommswizzle-paramsbase-true) | Stores the runtime core split. |
| [`ParamsBase<true>::CoreSplit()`](#blockcommswizzle-paramsbase-true-coresplit) | Reads the dynamic core split. |
| [`UpdateProblem()`](#blockcommswizzleupdateproblem) | Updates the current shape and sets or derives task counts per dimension. |
| [`GetCoreLoop()`](#blockcommswizzlegetcoreloop) | Gets the total task count across cores this round. |
| [`GetRealCore()`](#blockcommswizzlegetrealcore) | Computes the core count for the selected split. |
| [`GetBlockCoord()`](#blockcommswizzlegetblockcoord) | Maps a task ID to the block row, column, and destination rank. |
| [`GetBlockOffset()`](#blockcommswizzlegetblockoffset) | Folds ranks into rows to locate the block in the concatenated matrix. |
| [`GetBlockOffsetInRank()`](#blockcommswizzlegetblockoffsetinrank) | Computes the starting row and column in a single rank's matrix. |
| [`GetActualBlockShapeByOffset()`](#blockcommswizzlegetactualblockshapebyoffset) | Clips partial rows and columns using element offsets within a rank. |
| [`GetActualBlockShape()`](#blockcommswizzlegetactualblockshape) | Clips partial rows and columns using block indices within a rank. |

### BlockSchedulerCopyGatherA · 5 member functions

| API | Description |
| --- | --- |
| [`GetCoreLoops()`](#blockschedulercopygatheragetcoreloops) | Computes the total block task count across all ranks. |
| [`GetBlockCoord()`](#blockschedulercopygatheragetblockcoord) | Recovers block indices and source rank from a linear task ID. |
| [`GetBlockOffset()`](#blockschedulercopygatheragetblockoffset) | Computes the block origin directly from a linear task ID. |
| [`GetActualBlockShapeByOffset()`](#blockschedulercopygatheragetactualblockshapebyoffset) | Gets actual dimensions from starting offsets, accounting for partial blocks. |
| [`GetActualBlockShape()`](#blockschedulercopygatheragetactualblockshape) | Gets actual dimensions from block indices, accounting for partial blocks. |

## `BlockCommSwizzle`

**Source** [`comm_block_swizzle.hpp` L27](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L27) · [L75](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L75) · [L78](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L78) · [L92](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L92) · [L102](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L102) · scheduler struct · `Catccos::Comm::Block`

### Description

Maps communication task IDs to destination ranks, block coordinates, and actual copy extents.

**Inheritance** Class template. No explicit base class. `Params` aliases `ParamsBase<IsDynamic>`.

### Declaration

```cpp
template <
    bool IsDynamic_,
    class CoreSplit_,
    uint32_t SWIZZLE_DIRECTION_ = 0,
    bool IS_DETERMINISTIC_ = false>
struct BlockCommSwizzle {
    // After default construction, set the block shape and core split before use.
    BlockCommSwizzle();
    // Construct a complete scheduler when per-rank block counts are known.
    BlockCommSwizzle(
        DistMatrixCoord const& problemShape_,
        MatrixCoord const& blockShapeInRank_,
        MatrixCoord const& coreSplit_,
        MatrixCoord const& loopsInRank_);
    // Pass a 2D block and core split, then call UpdateProblem.
    BlockCommSwizzle(
        MatrixCoord const& blockShapeInRank_,
        MatrixCoord const& coreSplit_);
    // Pass a 3D block and core split, then call UpdateProblem.
    BlockCommSwizzle(DistMatrixCoord const& blockShape_, MatrixCoord const& coreSplit_);
};
```

### Parameters

### Input Matrix size per rank, total rank count, communication block shape, and core split

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `IsDynamic_` | `bool` | Selects the runtime or compile-time `Params` implementation. |
| `CoreSplit_` | `class` | Static core split type. `ToCoord()` returns `[data cores, rank cores]` as two `uint32_t` values. |
| `SWIZZLE_DIRECTION_` | `uint32_t = 0` | 0 groups by data block within each rank. 1 groups by rank. Deterministic scheduling supports only 0. |
| `IS_DETERMINISTIC_` | `bool = false` | If true, uses `[total cores, 1]` with the product of both components as the total. Pads tasks at the end of each rank. |

**Constructor Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `problemShape_` | `DistMatrixCoord const&` | `[rows this round, columns, ranks]`, three `uint32_t` values. The first pair specifies the valid per-rank region. For AllGather of A, pass `[valid rows this round, K, RankSize]`. |
| `blockShapeInRank_` | `MatrixCoord const&` | `[block height, block width]`, two `uint32_t` values. Rows and columns per block. Each block covers one rank. |
| `blockShape_` | `DistMatrixCoord const&` | `[block height, block width, ranks covered]`, three `uint32_t` values specifying rows, columns, and ranks per block. |
| `coreSplit_` | `MatrixCoord const&` | `[data cores, rank cores]`, two positive `uint32_t` values. For example, `[4, 2]` assigns 4 cores along the data dimension in 2 rank groups, for 8 cores total. |
| `loopsInRank_` | `MatrixCoord const&` | `[row blocks, column blocks]`, two `uint32_t` counts in blocks. The rank block count comes from `problemShape_.rank()`. |

### Output A scheduler. Call `GetBlockCoord` to find the rank and block, then query offsets and partial block sizes

### Constraints

Block height, width, and both core split dimensions must be positive. Deterministic scheduling supports only direction 0.

### Example

**AllGather MatMul** · Updating the communication range on AIV before each AllGather round

Matrix A is batched by row. The last batch may be smaller than a full round, so the scheduler recomputes task bounds from the remaining rows.

```cpp
// Reuse commBlockShape [height, width] and commCoreSplit [data cores, rank cores] across rounds.
CommScheduler commScheduler(commBlockShape, commCoreSplit);
for (uint32_t commIdx = 0; commIdx < commLoops; ++commIdx) {
    // Process only remaining rows in the last round. A always has K columns.
    auto rows = Min(commSizeM, params.problemShape.m() - commIdx * commSizeM);
    // shape is [valid rows this round, K, RankSize]. blocks holds only [row blocks, column blocks].
    Catccos::DistMatrixCoord shape{rows, params.problemShape.k(), params.rankSize};
    auto blocks = CeilDiv(MatrixCoord(shape.GetCoordInRank()), commBlockShape);
    commScheduler.UpdateProblem(shape, blocks);

    // AIV cores take tasks by core ID and advance by the number of communication cores.
    auto step = commScheduler.GetRealCore();
    auto tasks = commScheduler.GetCoreLoop();
    // Iterate over tasks using this core's ID and step to find each block's destination.
}
```

**Source locations** [Scheduler selection L68](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L68) · [Round range update L342](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L342)

**Partitioning example** Each of 4 ranks holds 130 rows and 64 columns. A problem shape of `[130, 64, 4]` and communication block of `[128, 64]` give `[2, 1]` row and column blocks per rank. Standard scheduling creates 8 tasks. Each final block copies only 2 rows.

**Which rank receives each of the four blocks first?**

Each rank has 2 row blocks × 2 column blocks, flattened in row-major order as blocks 0 to 3. The horizontal axis shows actual rank IDs and the vertical axis shows block IDs within each rank. This example uses 4 ranks, `coreSplit = [2, 2]`, and no deterministic padding.

![Task IDs for the same communication blocks under different traversal directions](../../../images/block_comm_swizzle.svg)

The starting rank changes with the data block. In direction 0, tasks 0 and 1 map to block 0 on rank 0 and block 1 on rank 1. In direction 1, they map to block 0 on ranks 0 and 2.

[GetBlockCoord L145](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L145) · [Rank offset L170](../../../../../include/catccos/catccos.hpp#L170)

**Related APIs** [`DistMatrixCoord`](../../../../../include/catccos/dist_coord.hpp#L23), [`BlockSchedulerCopyGatherA`](#blockschedulercopygathera)

[Back to Index](#api-index)

## BlockCommSwizzle ParamsBase false

**Source** [`comm_block_swizzle.hpp` L47](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L47) · [L50](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L50) · parameter struct · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Gets a fixed core split from the template type.

**Inheritance** Explicit specialization of the nested `ParamsBase` template. No explicit base class.

### Declaration

```cpp
template <>
struct ParamsBase<false> {
    // Default construction.
    ParamsBase();
};
```

### Parameters

### Input No runtime parameters. Uses `CoreSplit_`

### Output With `IsDynamic_ = false`, `Params` aliases `ParamsBase<false>`. `CoreSplit()` returns a 2D `MatrixCoord` with two `uint32_t` components, `[data cores, rank cores]`

### Constraints

Used when `IsDynamic_` is `false`. `CoreSplit_` must provide a static `ToCoord()` method.

### Example

```cpp
// The scheduler's type alias determines the static configuration.
using Scheduler = Catccos::Comm::Block::BlockCommSwizzle<false, CoreSplit>;
Scheduler::Params params{};
```

[Back to Index](#api-index)

## BlockCommSwizzle ParamsBase false CoreSplit

**Source** [`comm_block_swizzle.hpp` L53](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L53) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Reads the static core split.

### Declaration

```cpp
static MatrixCoord CoreSplit();
```

### Parameters

### Input No explicit parameters. The `CoreSplit_` template type supplies the shape

### Output A `MatrixCoord` with two `uint32_t` values, `[data cores, rank cores]`. Their product gives the number of communication cores

### Constraints

For static core splits only. Both dimensions must be positive.

### Example

```cpp
// Read the compile-time core counts along the data and rank dimensions.
auto split = Scheduler::Params::CoreSplit();
```

**Related APIs** [`ParamsBase<false>`](#blockcommswizzle-paramsbase-false)

[Back to Index](#api-index)

## BlockCommSwizzle ParamsBase true

**Source** [`comm_block_swizzle.hpp` L56](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L56) · [L61](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L61) · [L64](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L64) · parameter struct · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Stores the runtime core split.

**Inheritance** Explicit specialization of the nested `ParamsBase` template. No explicit base class.

### Declaration

```cpp
template <>
struct ParamsBase<true> {
    // Set coreSplit after default construction.
    ParamsBase();
    // Store the supplied shape.
    ParamsBase(MatrixCoord coreSplit_);
};
```

### Parameters

### Input A 2D core split

| Name | Type | Description and Values |
| --- | --- | --- |
| `coreSplit_` | `MatrixCoord` | `[data cores, rank cores]`, two positive `uint32_t` values. For example, `[4, 2]` assigns 4 cores along the data dimension in 2 rank groups, for 8 cores total. |

### Output With `IsDynamic_ = true`, `Params` aliases `ParamsBase<true>`. `CoreSplit()` returns a 2D `MatrixCoord` with two `uint32_t` components, `[data cores, rank cores]`

### Constraints

Used when `IsDynamic_` is `true`. Set a valid core split after default construction.

### Example

```cpp
// Split 8 cores into 2 groups of 4 along the data dimension.
using Scheduler = Catccos::Comm::Block::BlockCommSwizzle<true, void>;
Scheduler::Params params{Catlass::MatrixCoord{4, 2}};
```

[Back to Index](#api-index)

## BlockCommSwizzle ParamsBase true CoreSplit

**Source** [`comm_block_swizzle.hpp` L67](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L67) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Reads the dynamic core split.

### Declaration

```cpp
MatrixCoord CoreSplit() const;
```

### Parameters

### Input No explicit parameters. Reads the object's stored `coreSplit`

### Output A `MatrixCoord` with two `uint32_t` values, `[data cores, rank cores]`. Their product gives the number of communication cores

### Constraints

Specify the split at construction or populate `coreSplit` before reading it.

### Example

```cpp
// Read runtime core counts for the current problem.
auto split = params.CoreSplit();
```

**Related APIs** [`ParamsBase<true>`](#blockcommswizzle-paramsbase-true)

[Back to Index](#api-index)

## `BlockCommSwizzle::UpdateProblem()`

**Source** [`comm_block_swizzle.hpp` L111](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L111) · [L118](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L118) · [L125](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L125) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Updates the current shape and sets or derives task counts per dimension.

### Declaration

```cpp
void UpdateProblem(
    DistMatrixCoord const& problemShape_,
    DistMatrixCoord const& loops_);

void UpdateProblem(
    DistMatrixCoord const& problemShape_,
    MatrixCoord const& loopsInRank_);

void UpdateProblem(DistMatrixCoord const& problemShape_);
```

### Parameters

### Input Matrix shape for this round and optional 2D or 3D block counts

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `problemShape_` | `DistMatrixCoord const&` | Input | `[rows this round, columns, ranks]`, three `uint32_t` values. The first pair specifies the valid per-rank region. For AllGather of A, pass `[valid rows this round, K, RankSize]`. |
| `loops_` | `DistMatrixCoord const&` | Input | `[row blocks, column blocks, rank blocks]`, three `uint32_t` values. Explicit counts bypass ceiling division by block size. |
| `loopsInRank_` | `MatrixCoord const&` | Input | `[row blocks, column blocks]`, two `uint32_t` counts in blocks. The rank block count comes from `problemShape_.rank()`. |

### Output `void`. Updates `problemShape` and `loops` while preserving the core split and block size. With only a shape, computes counts by ceiling division along each dimension

### Constraints

Initialize the block shape and core split first. Explicit block counts must match the actual window.

### Example

```cpp
// With 130 rows left in the final round, recompute task counts from the block size.
commScheduler.UpdateProblem(Catccos::DistMatrixCoord{130, 64, 4});
```

**Related APIs** [`GetCoreLoop()`](#blockcommswizzlegetcoreloop)

[Back to Index](#api-index)

## `BlockCommSwizzle::GetCoreLoop()`

**Source** [`comm_block_swizzle.hpp` L132](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L132) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Gets the total task count across cores this round.

### Declaration

```cpp
uint32_t GetCoreLoop() const;
```

### Parameters

### Input No explicit parameters. Reads `loops` and the core split

### Output A `uint32_t`, normally row blocks × column blocks × rank blocks. Deterministic scheduling first rounds each rank's block count up to a multiple of `coreSplit.row()`

### Constraints

Set this round's shape first. Deterministic counts may include padding. Validate blocks before access.

### Example

```cpp
// Get this round's total tasks across communication cores.
auto tasks = commScheduler.GetCoreLoop();
```

**Related APIs** [`GetRealCore()`](#blockcommswizzlegetrealcore), [`GetBlockCoord()`](#blockcommswizzlegetblockcoord)

[Back to Index](#api-index)

## `BlockCommSwizzle::GetRealCore()`

**Source** [`comm_block_swizzle.hpp` L142](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L142) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Computes the core count for the selected split.

### Declaration

```cpp
uint32_t GetRealCore() const;
```

### Parameters

### Input No explicit parameters. Reads `coreSplit`

### Output A `uint32_t` equal to `coreSplit.row() × coreSplit.column()`

### Constraints

Both core split dimensions must be positive. Their product is each core's stride through linear task IDs.

### Example

```cpp
// Get the task ID increment for the next task.
auto step = commScheduler.GetRealCore();
```

[Back to Index](#api-index)

## `BlockCommSwizzle::GetBlockCoord()`

**Source** [`comm_block_swizzle.hpp` L145](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L145) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Maps a task ID to the block row, column, and destination rank.

### Declaration

```cpp
DistMatrixCoord GetBlockCoord(uint32_t taskIdx) const;
```

### Parameters

### Input Global task ID assigned to this core

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `taskIdx` | `uint32_t` | Input | Zero-based task ID below `GetCoreLoop()`. |

### Output A `DistMatrixCoord` with three `uint32_t` block indices, `[row block, column block, rank block]`. For one rank per block, the third index is the peer rank. Check deterministic padding blocks for out-of-range indices before copying

### Constraints

`taskIdx` must be below `GetCoreLoop()`. Deterministic scheduling may still generate padding blocks outside the actual grid.

### Example

```cpp
// Find the row block, column block, and destination for this task.
auto coord = commScheduler.GetBlockCoord(taskIdx);
```

**Related APIs** [`GetBlockOffset()`](#blockcommswizzlegetblockoffset), [`GetBlockOffsetInRank()`](#blockcommswizzlegetblockoffsetinrank)

[Back to Index](#api-index)

## `BlockCommSwizzle::GetBlockOffset()`

**Source** [`comm_block_swizzle.hpp` L152](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L152) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Folds ranks into rows to locate the block in the concatenated matrix.

### Declaration

```cpp
MatrixCoord GetBlockOffset(DistMatrixCoord blockCoord) const;
```

### Parameters

### Input 3D block coordinates including the rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockCoord` | `DistMatrixCoord` | Input | `[row block, column block, rank block]`, three `uint32_t` values from `GetBlockCoord`. For one rank per block, the third value is the peer rank. |

### Output A `MatrixCoord` with two `uint32_t` values, `[concatenated row offset, column offset]`. Row offset equals `(rank block × row blocks per rank + row block) × block height`. Column offset equals `column block × block width`. Never use the out-of-range result `[UINT_MAX, UINT_MAX]` as an address

### Constraints

Include the rank in the input. Never use the out-of-range result `[UINT_MAX, UINT_MAX]` as a tensor index.

### Example

```cpp
// Locate the destination block in the matrix concatenated by rank.
auto offset = commScheduler.GetBlockOffset(coord);
```

**Related APIs** [`GetBlockOffsetInRank()`](#blockcommswizzlegetblockoffsetinrank)

[Back to Index](#api-index)

## `BlockCommSwizzle::GetBlockOffsetInRank()`

**Source** [`comm_block_swizzle.hpp` L167](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L167) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Computes the starting row and column in a single rank's matrix.

### Declaration

```cpp
MatrixCoord GetBlockOffsetInRank(MatrixCoord blockCoordInRank) const;
```

### Parameters

### Input 2D block indices excluding the rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockCoordInRank` | `MatrixCoord` | Input | `[row block, column block]`, two zero-based `uint32_t` block indices within a rank. |

### Output A `MatrixCoord` with two `uint32_t` values, `[row offset within rank, column offset within rank]`. Multiply the row and column block indices by block height and width respectively. Never use the out-of-range result `[UINT_MAX, UINT_MAX]` as an address

### Constraints

Pass only 2D block indices within a rank. Out-of-range indices yield `[UINT_MAX, UINT_MAX]`.

### Example

```cpp
// Drop the rank dimension and locate the data in the local slice of A.
auto local = commScheduler.GetBlockOffsetInRank({coord.row(), coord.column()});
```

**Related APIs** [`GetActualBlockShapeByOffset()`](#blockcommswizzlegetactualblockshapebyoffset)

[Back to Index](#api-index)

## `BlockCommSwizzle::GetActualBlockShapeByOffset()`

**Source** [`comm_block_swizzle.hpp` L176](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L176) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Clips partial rows and columns using element offsets within a rank.

### Declaration

```cpp
MatrixCoord GetActualBlockShapeByOffset(MatrixCoord blockOffset);
```

### Parameters

### Input 2D origin in elements

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockOffset` | `MatrixCoord` | Input | `[starting row, starting column]`, two `uint32_t` offsets from the top left of one rank's matrix, excluding rows on other ranks. |

### Output A `MatrixCoord` with two `uint32_t` values, `[valid rows, valid columns]`. Each extent is the smaller of the block size and remaining length. A dimension starting beyond the rank's bounds yields 0

### Constraints

Pass element offsets within a single rank. Global offsets in the concatenated matrix are invalid.

### Example

```cpp
// Clip the last block starting at row 128 to the remaining rows this round.
auto extent = commScheduler.GetActualBlockShapeByOffset({128, 0});
```

With per-rank shape `[130, 64]` and block size `[128, 64]`, block `[1, 0]` starts at `[128, 0]`. Two rows remain, giving a copy extent of `[2, 64]`.

[Back to Index](#api-index)

## `BlockCommSwizzle::GetActualBlockShape()`

**Source** [`comm_block_swizzle.hpp` L184](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L184) · `Catccos::Comm::Block::BlockCommSwizzle`

### Description

Clips partial rows and columns using block indices within a rank.

### Declaration

```cpp
MatrixCoord GetActualBlockShape(MatrixCoord blockCoordInRank) const;
```

### Parameters

### Input 2D coordinates in blocks

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockCoordInRank` | `MatrixCoord` | Input | `[row block, column block]`, two zero-based `uint32_t` block indices within a rank. |

### Output A `MatrixCoord` with two `uint32_t` values, `[valid rows, valid columns]`. Each extent is the smaller of the block size and remaining length. A dimension starting beyond the rank's bounds yields 0

### Constraints

Pass row and column block indices within a rank. Skip the transfer if either returned dimension is 0.

### Example

```cpp
// Query the actual height and width of the second row block.
auto extent = commScheduler.GetActualBlockShape({1, 0});
```

With per-rank shape `[130, 64]` and block size `[128, 64]`, block `[1, 0]` starts at `[128, 0]`. Two rows remain, giving a copy extent of `[2, 64]`.

[Back to Index](#api-index)

## `BlockSchedulerCopyGatherA`

**Source** [`comm_block_swizzle.hpp` L193](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L193) · [L199](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L199) · [L202](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L202) · [L209](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L209) · scheduler struct · `Catccos::Comm::Block`

### Description

Indexes gather tasks for A by rank, row block, and column block.

**Inheritance** Non-template struct. No explicit base class.

### Declaration

```cpp
struct BlockSchedulerCopyGatherA {
    // Set the grid before use after default construction.
    BlockSchedulerCopyGatherA() = default;
    // Specify the block size along every dimension.
    BlockSchedulerCopyGatherA(
        DistMatrixCoord const& problemShape_,
        DistMatrixCoord const& tileShape_);
    // Infer the remaining dimensions from a 2D block size.
    BlockSchedulerCopyGatherA(
        DistMatrixCoord const& problemShape_,
        MatrixCoord const& tileShapeMN_);
};
```

### Parameters

### Input Global shape and explicit block shape, or just block height and width

**Constructor Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `problemShape_` | `DistMatrixCoord const&` | `[rows per rank, columns per rank, ranks]`, three `uint32_t` values. The first pair describes each rank's slice of A to copy. The last counts participating ranks. |
| `tileShape_` | `DistMatrixCoord const&` | `[block rows, block columns, ranks covered]`, three positive `uint32_t` values specifying transfer block dimensions. |
| `tileShapeMN_` | `MatrixCoord const&` | `[block rows, block columns]`, two positive `uint32_t` values. Each block covers one rank. |

### Output A scheduler that computes row, column, and rank block counts by ceiling division of each problem dimension by its block size

### Constraints

Each tile dimension must be positive. With a 2D tile shape, each tile covers one rank.

### Example

```cpp
// Schedule 128-row tiles on 4 ranks with 130 rows and 64 columns each.
Catccos::Comm::Block::BlockSchedulerCopyGatherA gather(
    Catccos::DistMatrixCoord{130, 64, 4}, Catlass::MatrixCoord{128, 64});
```

**Columns first, then rows, then ranks**

Consider two ranks with 2 row blocks and 4 column blocks each. The column index changes fastest. Traversal advances to the next row after finishing a full row.

![Traversal by column, row, then rank](../../../images/copy_gather_a.svg)

Each block covers one rank. With `[128, 64]` blocks, task 5 starts at row 128, column 64 on rank 0. Both indices start at 0.

[GetBlockCoord L217](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L217)

**Related APIs** [`DistMatrixCoord`](../../../../../include/catccos/dist_coord.hpp#L23)

[Back to Index](#api-index)

## `BlockSchedulerCopyGatherA::GetCoreLoops()`

**Source** [`comm_block_swizzle.hpp` L214](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L214) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### Description

Computes the total block task count across all ranks.

### Declaration

```cpp
uint32_t GetCoreLoops() const;
```

### Parameters

### Input No explicit parameters. Reads the computed block counts in each dimension

### Output A `uint32_t` task count equal to the product of row, column, and rank block counts

### Constraints

Set the problem and tile shapes first. The result includes the rank dimension. Each core uses its own stride.

### Example

```cpp
// 4 ranks with 2 row blocks and 1 column block each give 8 tasks.
auto tasks = gather.GetCoreLoops();
```

[Back to Index](#api-index)

## `BlockSchedulerCopyGatherA::GetBlockCoord()`

**Source** [`comm_block_swizzle.hpp` L217](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L217) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### Description

Recovers block indices and source rank from a linear task ID.

### Declaration

```cpp
DistMatrixCoord GetBlockCoord(uint32_t loopIdx) const;
```

### Parameters

### Input Task ID assigned to the current core

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | Input | Zero-based task ID below `GetCoreLoops()`. |

### Output A `DistMatrixCoord` with three `uint32_t` values, `[row block, column block, rank block]`. Column blocks change fastest, then row blocks, then rank blocks

### Constraints

`loopIdx` must be below `GetCoreLoops()`. The per-rank row and column grid must be nonempty.

### Example

```cpp
// With 2 blocks per rank, task 2 is the first block on rank 1.
auto coord = gather.GetBlockCoord(2);
```

[Back to Index](#api-index)

## `BlockSchedulerCopyGatherA::GetBlockOffset()`

**Source** [`comm_block_swizzle.hpp` L226](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L226) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### Description

Computes the block origin directly from a linear task ID.

### Declaration

```cpp
DistMatrixCoord GetBlockOffset(uint32_t loopIdx) const;
```

### Parameters

### Input Task ID assigned to the current core

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | Input | Zero-based task ID below `GetCoreLoops()`. |

### Output A `DistMatrixCoord` with three `uint32_t` values, `[starting row, starting column, starting rank]`. Multiply each block index by the corresponding block size to obtain the origin

### Constraints

Pass a linear task ID in `[0, GetCoreLoops())`. Returns starting row, column, and rank offsets.

### Example

```cpp
// Get the element origin directly from the task ID.
auto offset = gather.GetBlockOffset(loopIdx);
```

[Back to Index](#api-index)

## `BlockSchedulerCopyGatherA::GetActualBlockShapeByOffset()`

**Source** [`comm_block_swizzle.hpp` L229](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L229) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### Description

Gets actual dimensions from starting offsets, accounting for partial blocks.

### Declaration

```cpp
DistMatrixCoord GetActualBlockShapeByOffset(
    DistMatrixCoord const& blockOffset) const;
```

### Parameters

### Input A valid data block origin

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockOffset` | `DistMatrixCoord const&` | Input | `[starting row, starting column, starting rank]`, three `uint32_t` values. The first pair locates the element within a rank. The third is the first rank covered. |

### Output A `DistMatrixCoord` with three `uint32_t` values, `[valid rows, valid columns, ranks covered]`. Each extent is the smaller of the block size and remaining length. Check the origin before calling

### Constraints

Every origin coordinate must be within the problem bounds. Unsigned subtraction beyond these bounds can give an incorrect length.

### Example

```cpp
// Compute the element origin before clipping the final block.
auto offset = gather.GetBlockOffset(loopIdx);
auto extent = gather.GetActualBlockShapeByOffset(offset);
```

[Back to Index](#api-index)

## `BlockSchedulerCopyGatherA::GetActualBlockShape()`

**Source** [`comm_block_swizzle.hpp` L235](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L235) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### Description

Gets actual dimensions from block indices, accounting for partial blocks.

### Declaration

```cpp
DistMatrixCoord GetActualBlockShape(DistMatrixCoord const& blockCoord) const;
```

### Parameters

### Input Valid grid coordinates

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockCoord` | `DistMatrixCoord const&` | Input | `[row block, column block, rank block]`, three zero-based `uint32_t` indices. Multiply each by the corresponding `tileShape` component to get the origin. |

### Output A `DistMatrixCoord` with three `uint32_t` values, `[valid rows, valid columns, ranks covered]`. Each extent is the smaller of the block size and remaining length. Check the origin before calling

### Constraints

Pass 3D block indices within the current grid. The third dimension of the returned shape counts ranks covered.

### Example

```cpp
// Copy only the remaining valid rows and columns in the last task.
auto coord = gather.GetBlockCoord(gather.GetCoreLoops() - 1);
auto extent = gather.GetActualBlockShape(coord);
```

[Back to Index](#api-index)

## Examples and Source Code

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

See the [operator list](../../../operators.md) for more examples.
