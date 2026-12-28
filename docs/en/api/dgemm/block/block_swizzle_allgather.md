# GemmBlockSwizzleAllGatherMesh

[简体中文](../../../../zh/api/dgemm/block/block_swizzle_allgather.md)

> [Source](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Assigns MatMul tasks to compute cores after AllGather.

**Operators** AllGather MatMul, MX AllGather MatMul · **Model** Dense

[View the matrix block traversal diagram](../../../design/swizzle.md)

## API Index

| API | Description |
| --- | --- |
| [`GemmBlockSwizzleAllGatherMesh`](#gemmblockswizzleallgathermesh) | Locates each AllGather MatMul compute block by alternating traversal direction across groups. |

### GemmBlockSwizzleAllGatherMesh · 5 member functions

| API | Description |
| --- | --- |
| [`GetCoreLoops()`](#gemmblockswizzleallgathermeshgetcoreloops) | Computes the total block task count across all ranks. |
| [`GetBlockCoord()`](#gemmblockswizzleallgathermeshgetblockcoord) | Recovers block indices and source rank from a linear task ID. |
| [`GetBlockOffset()`](#gemmblockswizzleallgathermeshgetblockoffset) | Computes the block origin directly from a linear task ID. |
| [`GetActualBlockShapeByOffset()`](#gemmblockswizzleallgathermeshgetactualblockshapebyoffset) | Gets actual dimensions from starting offsets, accounting for partial blocks. |
| [`GetActualBlockShape()`](#gemmblockswizzleallgathermeshgetactualblockshape) | Gets actual dimensions from block indices, accounting for partial blocks. |

## `GemmBlockSwizzleAllGatherMesh`

**Source** [`block_swizzle_allgather.hpp` L31](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L31) · [L38](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L38) · [L41](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L41) · [L48](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L48) · scheduler struct · `Catccos::DGemm::Block`

### Description

Locates each AllGather MatMul compute block by alternating traversal direction across groups.

**Inheritance** Class template with no explicit base class. Two template parameters set the group size and traversal direction.

### Declaration

```cpp
template <uint32_t SWIZZLE_OFFSET = 1, uint32_t SWIZZLE_DIRECTION = 0>
struct GemmBlockSwizzleAllGatherMesh {
    // Set the grid before use after default construction.
    GemmBlockSwizzleAllGatherMesh() = default;
    // Specify the block size along every dimension.
    GemmBlockSwizzleAllGatherMesh(
        DistGemmCoord const& problemShape_,
        DistGemmCoord const& tileShape_);
    // Infer the remaining dimensions from a 2D block size.
    GemmBlockSwizzleAllGatherMesh(
        DistGemmCoord const& problemShape_,
        MatrixCoord const& tileShapeMN_);
    // See the remaining members below.
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `SWIZZLE_OFFSET` | `uint32_t, default 1` | Positive number of row or column blocks per group. |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | 0 groups by row and reverses column order in odd groups. 1 groups by column and reverses row order in odd groups. |

**Constructor Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `problemShape_` | `DistGemmCoord const&` | `[M, N, K, sources]`, four `uint32_t` values. M counts A rows per source, N counts B columns, and K is the shared dimension. If the local rank was computed separately, the source count is `RankSize − 1`. |
| `tileShape_` | `DistGemmCoord const&` | `[tile M, tile N, tile K, sources covered]`, four positive `uint32_t` values giving output rows, columns, shared dimension length, and sources per block. This schedule requires the full K dimension. |
| `tileShapeMN_` | `MatrixCoord const&` | `[tile M, tile N]`, two `uint32_t` values specifying output block rows and columns. Each block spans the full K dimension and handles one source. |

### Output A scheduler that computes block counts for M, N, K, and sources by ceiling division by the corresponding block sizes

### Constraints

`SWIZZLE_OFFSET` and block sizes must be positive. `SWIZZLE_DIRECTION` must be 0 or 1.

`GetBlockCoord` always returns K block index 0. Use the full K dimension per block so extra K iterations are not treated as independent compute blocks.

### Example

**Row and column grouping for the same matrix**

Each of two sources has 2 M blocks and 4 N blocks. Flatten the source and M dimensions into 4 rows and keep K intact. The diagram uses `SWIZZLE_OFFSET = 2` to show the reversals.

![Task IDs for two sources in a 4 × 4 grid with both traversal directions](../../../images/matrix_swizzle.svg)

From task 7 to 8, direction 0 moves to the next group and then left. Direction 1 moves to the group on the right and then up. Source indices apply only within this schedule. Skip the local rank ID if its computation ran separately.

[GetBlockCoord L59](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L59)

**AllGather MatMul** · Assigning MatMul tasks for received remote data on AIC

The local slice of A has already been processed. The remote schedule covers `RankSize − 1` sources. AIC cores take tasks by core ID and compute partial blocks at their actual sizes.

```cpp
// Each group spans up to 7 column blocks. Direction 1 reverses row traversal between groups.
using Scheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;
// This round uses [valid M, N, K, RankSize − 1]. With just [tile M, tile N], each block covers all of K.
Scheduler scheduler(actualProblemShape, blockShape.GetCoordMN());

// Once the current slot is ready, each AIC takes compute tasks with the core count as its stride.
for (uint32_t i = aicoreIdx; i < scheduler.GetCoreLoops(); i += aicoreNum) {
    // offset is [M offset, N offset, K offset, source offset]. shape gives actual extents.
    auto offset = scheduler.GetBlockOffset(i);
    auto shape = scheduler.GetActualBlockShapeByOffset(offset);
    // Remote task indices exclude the local rank. Recover the actual rank ID before locating A in the receive slot.
    auto srcRank = offset.rank();
    if (srcRank >= params.rankIdx) {
        ++srcRank;
    }
    // Locate matrices using srcRank and offset. Use shape to bound partial blocks.
}
```

**Source locations** [Scheduler parameters L67](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L67) · [Remote compute loop L261](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L261)

**Related APIs** [`DistGemmCoord`](../../../../../include/catccos/dist_coord.hpp#L72)

[Back to Index](#api-index)

## `GemmBlockSwizzleAllGatherMesh::GetCoreLoops()`

**Source** [`block_swizzle_allgather.hpp` L56](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L56) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### Description

Computes the total block task count across all ranks.

### Declaration

```cpp
uint32_t GetCoreLoops() const;
```

### Parameters

No explicit parameters. Reads computed block counts in each dimension.

### Output A `uint32_t` task count equal to the product of block counts along M, N, K, and rank

### Constraints

Initialize the scheduler with a tile shape first. Returns the total task count shared by all cores.

### Example

```cpp
// Get the loop limit. Each core advances by the core count.
auto tasks = scheduler.GetCoreLoops();
```

[Back to Index](#api-index)

## `GemmBlockSwizzleAllGatherMesh::GetBlockCoord()`

**Source** [`block_swizzle_allgather.hpp` L59](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L59) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### Description

Recovers block indices and source rank from a linear task ID.

### Declaration

```cpp
DistGemmCoord GetBlockCoord(uint32_t loopIdx) const;
```

### Parameters

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | Input | Zero-based task ID below `GetCoreLoops()`. |

### Output A `DistGemmCoord` with four `uint32_t` values, `[M block, N block, K block, source block]`. Traversal groups the flattened source and M dimensions. The K block is always 0. Skip the local rank when translating source indices to ranks if it was processed separately

### Constraints

`loopIdx` must be below `GetCoreLoops()`. Convert the returned block indices before using them as element offsets.

### Example

```cpp
// Convert the assigned valid task ID to 4D block indices.
auto block = scheduler.GetBlockCoord(loopIdx);
```

[Back to Index](#api-index)

## `GemmBlockSwizzleAllGatherMesh::GetBlockOffset()`

**Source** [`block_swizzle_allgather.hpp` L93](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L93) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### Description

Computes the block origin directly from a linear task ID.

### Declaration

```cpp
DistGemmCoord GetBlockOffset(uint32_t loopIdx) const;
```

### Parameters

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | Input | Zero-based task ID below `GetCoreLoops()`. |

### Output A `DistGemmCoord` with four `uint32_t` values, `[M offset, N offset, K offset, source offset]`. Multiplying each block index by its block size gives A's starting row, B's starting column, the shared dimension origin, and the source index

### Constraints

`loopIdx` must be below `GetCoreLoops()`. Offsets already include the block size multiplier.

### Example

```cpp
// Find this compute block's first row, first column, and source.
auto offset = scheduler.GetBlockOffset(loopIdx);
```

[Back to Index](#api-index)

## `GemmBlockSwizzleAllGatherMesh::GetActualBlockShapeByOffset()`

**Source** [`block_swizzle_allgather.hpp` L96](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L96) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### Description

Gets actual dimensions from starting offsets, accounting for partial blocks.

### Declaration

```cpp
DistGemmCoord GetActualBlockShapeByOffset(DistGemmCoord blockOffset) const;
```

### Parameters

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockOffset` | `DistGemmCoord` | Input | `[M offset, N offset, K offset, source offset]`, four `uint32_t` values locating A's first row, B's first column, the shared dimension origin, and the first source index. |

### Output A `DistGemmCoord` with four `uint32_t` values, `[valid M, valid N, valid K, sources]`. The first three give output rows, columns, and shared dimension length. Each extent is the smaller of the block size and remaining length. Verify the origin before calling

### Constraints

Pass element offsets with an origin within the problem shape.

### Example

```cpp
// Clip partial blocks from their origin to avoid out-of-bounds accesses.
auto offset = scheduler.GetBlockOffset(loopIdx);
auto actual = scheduler.GetActualBlockShapeByOffset(offset);
```

[Back to Index](#api-index)

## `GemmBlockSwizzleAllGatherMesh::GetActualBlockShape()`

**Source** [`block_swizzle_allgather.hpp` L102](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L102) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### Description

Gets actual dimensions from block indices, accounting for partial blocks.

### Declaration

```cpp
DistGemmCoord GetActualBlockShape(DistGemmCoord blockCoord);
```

### Parameters

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `blockCoord` | `DistGemmCoord` | Input | `[M block, N block, K block, source block]`, four zero-based `uint32_t` indices. Multiply each by the corresponding tile size to get the origin. The K block index is 0 for this schedule. |

### Output A `DistGemmCoord` with four `uint32_t` values, `[valid M, valid N, valid K, sources]`. The first three give output rows, columns, and shared dimension length. Each extent is the smaller of the block size and remaining length. Verify the origin before calling

### Constraints

Pass grid block indices without multiplying by block sizes.

### Example

```cpp
// Compute valid extents directly from the task's block indices.
auto block = scheduler.GetBlockCoord(loopIdx);
auto actual = scheduler.GetActualBlockShape(block);
```

[Back to Index](#api-index)

## Examples and Source Code

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

See the [operator list](../../../operators.md) for more examples.
