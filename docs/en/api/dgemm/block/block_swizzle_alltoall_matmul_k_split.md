# GemmBlockSwizzleAllToAllMatmulKSplit

[简体中文](../../../../zh/api/dgemm/block/block_swizzle_alltoall_matmul_k_split.md)

> [Source](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Partitions compute blocks for MXFP8 AllToAll MatMul Split K on Ascend 950PR&950DT series products.

**Operators** AllToAll MatMul Split K · **Model** Dense

[View the block traversal diagram](../../../design/swizzle.md)

**Inheritance** `GemmBlockSwizzleAllToAllMatmulKSplit` is a struct template with no explicit base class. Template arguments control only block order. The compute block determines the actual source for each K slice.

## API Index

| API | Description |
| --- | --- |
| [`GemmBlockSwizzleAllToAllMatmulKSplit`](#gemmblockswizzlealltoallmatmulksplit) | Partitions output along M and N. Each block covers the full K dimension and one rank. |
| [`GetCoreLoops`](#getcoreloops) | Returns the product of M block count, N block count, and rank count. |
| [`GetBlockCoord`](#getblockcoord) | Returns the block coordinates, including the rank dimension, for a block index. |
| [`GetBlockOffset`](#getblockoffset) | Converts a task ID or iterator position to the current block's matrix offset. |
| [`GetActualBlockShapeByOffset`](#getactualblockshapebyoffset) | Clips boundary blocks using element offsets and returns valid dimensions. |
| [`GetActualBlockShape`](#getactualblockshape) | Returns the actual block shape clipped to matrix bounds. |
| [`GetSymmetricStageStride`](#getsymmetricstagestride) | Returns the distance between adjacent symmetric buffer slot origins in elements of A. |

## Template Parameters

### [`GemmBlockSwizzleAllToAllMatmulKSplit`](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L35)

```cpp
template <uint32_t SWIZZLE_OFFSET = 1, uint32_t SWIZZLE_DIRECTION = 0>
struct GemmBlockSwizzleAllToAllMatmulKSplit;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `SWIZZLE_OFFSET` | `uint32_t = 1` | Number of row or column blocks per group. Must be positive. |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | `0` groups by row and `1` by column. |

## API Reference

### `GemmBlockSwizzleAllToAllMatmulKSplit`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L44](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L44) · [L47](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L47)

### Description

Partitions output along M and N. Each block covers the full K dimension and one rank.

### Declaration

```cpp
CATLASS_DEVICE GemmBlockSwizzleAllToAllMatmulKSplit() = default;
CATLASS_DEVICE GemmBlockSwizzleAllToAllMatmulKSplit(
    DistGemmCoord const& problemShape_, MatrixCoord const& tileShapeMN_, uint32_t commRows_,
    int64_t alignedLocalK_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape_` | `DistGemmCoord const&` | `[m, n, k, rank]`, four `uint32_t` values. Logical problem shape for this schedule, including the distributed rank dimension. |
| `tileShapeMN_` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `commRows_` | `uint32_t` | Rows in this round's communication or receive window. |
| `alignedLocalK_` | `int64_t` | Padded row stride of each received A slice in elements. |

### Constraints

Block sizes, `commRows`, and aligned K length must be positive. `SWIZZLE_DIRECTION` must be 0 or 1. Group size must be positive.

### Example

```cpp
// Configure the K-slice scheduler with this round's matrix shape and receive slot row count.
using Scheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllToAllMatmulKSplit<>;
Scheduler scheduler(problemShape, tileShapeMN, commRows, alignedLocalK);
```

### `GetCoreLoops`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L56](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L56)

### Description

Returns the product of M block count, N block count, and rank count.

### Declaration

```cpp
CATLASS_DEVICE uint32_t GetCoreLoops() const;
```

### Parameters

No explicit parameters.

### Constraints

Initialize the scheduler with a tile shape first. Returns the total task count shared by all cores.

### Example

```cpp
// Get the loop limit. Each core advances by the core count.
auto tasks = scheduler.GetCoreLoops();
```

### `GetBlockCoord`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L59](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L59)

### Description

Returns the block coordinates, including the rank dimension, for a block index.

Returns `[m, n, k, rank]` as four `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE DistGemmCoord GetBlockCoord(uint32_t loopIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `loopIdx` | `uint32_t` | Zero-based flattened task index. |

### Constraints

`loopIdx` must be below `GetCoreLoops()`. Convert the returned block indices before using them as element offsets.

### Example

```cpp
// Convert the assigned valid task ID to 4D block indices.
auto block = scheduler.GetBlockCoord(loopIdx);
```

### `GetBlockOffset`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L93](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L93)

### Description

Converts a task ID or iterator position to the current block's matrix offset.

Returns `[m, n, k, rank]` as four `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE DistGemmCoord GetBlockOffset(uint32_t loopIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `loopIdx` | `uint32_t` | Zero-based flattened task index. |

### Constraints

`loopIdx` must be below `GetCoreLoops()`. Offsets already include the block size multiplier.

### Example

```cpp
// Find this compute block's first row, first column, and source.
auto offset = scheduler.GetBlockOffset(loopIdx);
```

### `GetActualBlockShapeByOffset`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L96](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L96)

### Description

Clips boundary blocks using element offsets and returns valid dimensions.

Returns `[m, n, k, rank]` as four `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE DistGemmCoord GetActualBlockShapeByOffset(DistGemmCoord blockOffset) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `DistGemmCoord` | `[m, n, k, rank]`, four `uint32_t` values. Block origin in elements, using the appropriate input or output coordinates. |

### Constraints

Pass element offsets with an origin within the problem shape.

### Example

```cpp
// Clip partial blocks from their origin to avoid out-of-bounds accesses.
auto offset = scheduler.GetBlockOffset(loopIdx);
auto actual = scheduler.GetActualBlockShapeByOffset(offset);
```

### `GetActualBlockShape`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L102](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L102)

### Description

Returns the actual block shape clipped to matrix bounds.

Returns `[m, n, k, rank]` as four `uint32_t` values.

### Declaration

```cpp
CATLASS_DEVICE DistGemmCoord GetActualBlockShape(DistGemmCoord blockCoord) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockCoord` | `DistGemmCoord` | `[m, n, k, rank]`, four `uint32_t` values. Current task coordinates in blocks. |

### Constraints

Pass grid block indices without multiplying by block sizes.

### Example

```cpp
// Compute valid extents directly from the task's block indices.
auto block = scheduler.GetBlockCoord(loopIdx);
auto actual = scheduler.GetActualBlockShape(block);
```

### `GetSymmetricStageStride`

**Source** [`block_swizzle_alltoall_matmul_k_split.hpp` L109](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L109)

### Description

Returns the distance between adjacent symmetric buffer slot origins in elements of A.

Each slot stores contiguous `[source rank, communication row, padded local K]` data. Returns `rankSize × commRows × alignedLocalK`.

### Declaration

```cpp
CATLASS_DEVICE int64_t GetSymmetricStageStride(uint32_t rankSize) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rankSize` | `uint32_t` | Number of source ranks per buffer slot. |

### Constraints

`rankSize` must match the source count used to allocate receive slots. The result counts elements. Account for the element type when converting to bytes.

### Example

```cpp
// Locate the symmetric receive slot for the next round.
auto stride = scheduler.GetSymmetricStageStride(rankSize);
```

## Examples and Source Code

- [`ascend950_mxfp8_alltoall_matmul_split_k_urma`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README_en.md) · [`ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h)
