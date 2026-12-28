# DistRowMajor

[简体中文](../../../zh/api/layout/dist_matrix.md)

> [Source](../../../../include/catccos/layout/dist_matrix.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

Calculate element offsets from row, column and rank strides.

**Operators** Operators using distributed row-major matrices · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`DistRowMajor`](#distrowmajor) | Describe a distributed row-major layout with a 3D shape and strides. |
| [`DistRowMajor::MakeAlignedLayout`](#distrowmajormakealignedlayout) | Align the row stride to the element width while retaining the logical column count. |
| [`DistRowMajor::GetOffset`](#distrowmajorgetoffset) | Convert row, column and rank to an element offset from the base. |
| [`DistRowMajor::GetTileLayout`](#distrowmajorgettilelayout) | Preserve parent strides and return a 3D or 2D submatrix layout. |
| [`DistRowMajor::shape`](#distrowmajorshape) | Read or modify the full shape or one extent. |
| [`DistRowMajor::stride`](#distrowmajorstride) | Read or modify all strides or one stride. |
| [`Capacity<DistRowMajor>`](#capacity-distrowmajor) | Calculate storage including row padding and gaps between ranks. |

## `DistRowMajor`

**Source** [`dist_matrix.hpp` L24](../../../../include/catccos/layout/dist_matrix.hpp#L24) · [L32](../../../../include/catccos/layout/dist_matrix.hpp#L32) · [L34](../../../../include/catccos/layout/dist_matrix.hpp#L34) · [L38](../../../../include/catccos/layout/dist_matrix.hpp#L38) · [L45](../../../../include/catccos/layout/dist_matrix.hpp#L45) · [L50](../../../../include/catccos/layout/dist_matrix.hpp#L50) · [L54](../../../../include/catccos/layout/dist_matrix.hpp#L54) · Layout class · `Catccos::layout`

### Description

Describe a distributed row-major layout with a 3D shape and strides.

**Inheritance** Non-template class with no explicit base. `MakeAlignedLayout<Element>` takes the element type separately.

### Declaration

```cpp
class DistRowMajor {
public:
    static constexpr int32_t RANK = 3;
    using Index = uint32_t;
    using LongIndex = int64_t;
    using Shape = Catlass::Coord<RANK, Index>;
    using Stride = Catlass::Coord<RANK, LongIndex>;

    // Default construction sets shape and strides to zero.
    constexpr DistRowMajor() = default;
    // Use the supplied 3D shape and strides.
    constexpr DistRowMajor(Shape const& shape, Stride const& stride);
    // Set each of the three extents and strides.
    constexpr DistRowMajor(
        Index rows,
        Index cols,
        Index ranks,
        LongIndex strideRows,
        LongIndex strideCols,
        LongIndex strideRanks);
    // Derive a contiguous layout from a 3D shape.
    constexpr DistRowMajor(Shape const& shape);
    // Derive a contiguous layout from row, column and rank counts.
    constexpr DistRowMajor(Index rows, Index cols, Index ranks);
    // Combine a 2D matrix shape and rank count.
    constexpr DistRowMajor(Catlass::MatrixCoord const& shape, Index ranks);
    // See the remaining members below.
};
```

### Parameters

**Type aliases** Shape is `Catlass::Coord<3, uint32_t>` for dimension extents. Stride is `Catlass::Coord<3, int64_t>` for strides in elements.

**Constructor parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `shape` | `Shape const&` | [rows per rank, columns per rank, ranks] (three uint32_t values). Columns exclude row padding. |
| `stride` | `Stride const&` | [row stride, column stride, rank stride] (three int64_t values). Each stride gives the number of elements to advance one position in its dimension. |
| `rows` | `Index` | Rows per rank. Index is uint32_t. |
| `cols` | `Index` | Logical columns per rank. |
| `ranks` | `Index` | Number of ranks in this layout. |
| `strideRows` | `LongIndex` | Distance between row starts in elements. LongIndex is int64_t. |
| `strideCols` | `LongIndex` | Distance between adjacent columns in a row, in elements. |
| `strideRanks` | `LongIndex` | Distance between the start addresses of adjacent rank regions, in elements. |
| `shape` | `Catlass::MatrixCoord const&` | [rows per rank, columns per rank] (two uint32_t values). This overload takes ranks separately. |

### Output A DistRowMajor layout. With shape alone, strides default to [cols, 1, rows × cols] in elements

### Constraints

Supply explicit strides in elements. Storage must cover the last rank's valid region.

### Example

**MatMul ReduceScatter** · An AIC stages intermediate results for other ranks in symmetric memory

Each destination occupies a contiguous segment of the current slot. The AIC writes by destination rank. The communication stage reads the corresponding shard.

```cpp
// Shape [rows, columns, ranks] = [4, 8, 2]. Contiguous strides are [8, 1, 32].
Catccos::layout::DistRowMajor layout{4, 8, 2};
Catccos::DistMatrixCoord pos{1, 2, 1};  // [row, column, rank] = [1, 2, 1].

// Skip the 32 elements of rank 0, then move one row and two columns. Offsets count elements.
auto offset = layout.GetOffset(pos);  // 32 + 1 × 8 + 2 = 42
```

**Source locations** [Construct the layout at L199](../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L199) · [Calculate the write address at L246](../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L246)

**Related APIs** [`DistRowMajor::MakeAlignedLayout`](#distrowmajormakealignedlayout), [`DistRowMajor::GetOffset`](#distrowmajorgetoffset), [`DistRowMajor::GetTileLayout`](#distrowmajorgettilelayout), [`DistRowMajor::shape`](#distrowmajorshape), [`DistRowMajor::stride`](#distrowmajorstride), [`Capacity<DistRowMajor>`](#capacity-distrowmajor)

## `DistRowMajor::MakeAlignedLayout`

**Source** [`dist_matrix.hpp` L59](../../../../include/catccos/layout/dist_matrix.hpp#L59) · [L68](../../../../include/catccos/layout/dist_matrix.hpp#L68) · [L74](../../../../include/catccos/layout/dist_matrix.hpp#L74) · Static function · `Catccos::layout`

### Description

Align the row stride to the element width while retaining the logical column count.

### Declaration

```cpp
template <class Element>
CATLASS_HOST_DEVICE constexpr static DistRowMajor MakeAlignedLayout(
    Shape const& shape);
template <class Element>
CATLASS_HOST_DEVICE constexpr static DistRowMajor MakeAlignedLayout(
    Index rows,
    Index cols,
    Index ranks);
template <class Element>
CATLASS_HOST_DEVICE constexpr static DistRowMajor MakeAlignedLayout(
    Catlass::MatrixCoord const& shape,
    Index ranks);
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `Element` | `class` | Matrix element type. Its bit width determines how many elements fit in 512 bytes. |

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `shape` | `Shape const&` | Input | [rows per rank, columns per rank, ranks] (three uint32_t values). Columns exclude row padding. |
| `rows` | `Index` | Input | Rows per rank. |
| `cols` | `Index` | Input | Logical columns. |
| `ranks` | `Index` | Input | Total rank count. |
| `shape` | `Catlass::MatrixCoord const&` | Input | [rows per rank, columns per rank] (two uint32_t values). This overload takes ranks separately. |

### Output A DistRowMajor layout. Align row storage to 512 bytes without changing the logical width. For padded width `p`, the strides are `[p, 1, rows × p]`

### Constraints

For 16-bit elements, align the row stride to 256 elements. Shape [4, 257, 2] gives strides [512, 1, 2048] and 2048 elements per rank.

### Example

```cpp
// Build a half-precision communication layout with 257 logical columns.
auto layout = Catccos::layout::DistRowMajor::MakeAlignedLayout<half>(4, 257, 2);
```

**Related APIs** [`DistRowMajor`](#distrowmajor-1), [`Capacity<DistRowMajor>`](#capacity-distrowmajor)

## `DistRowMajor::GetOffset`

**Source** [`dist_matrix.hpp` L80](../../../../include/catccos/layout/dist_matrix.hpp#L80) · `Catccos::layout`

### Description

Convert row, column and rank to an element offset from the base.

### Declaration

```cpp
constexpr LongIndex GetOffset(DistMatrixCoord const& coord) const;
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `coord` | `DistMatrixCoord const&` | Input | [row, column, rank] (three uint32_t values). The first two indices locate a local element. The third selects the shard. Check all zero-based indices before calling. |

### Output LongIndex (int64_t). Returns row × stride(0) + column × stride(1) + rank × stride(2) in elements

### Constraints

Keep every component within the layout bounds. The result counts elements.

### Example

```cpp
// Find the element offset of row 2, column 3 on rank 1 for the communication block.
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto offset = layout.GetOffset({2, 3, 1});  // 1 × 32 + 2 × 8 + 3 = 51
```

**Related APIs** [`DistRowMajor`](#distrowmajor), [`DistMatrixCoord`](../../../../include/catccos/dist_coord.hpp#L23)

## `DistRowMajor::GetTileLayout`

**Source** [`dist_matrix.hpp` L85](../../../../include/catccos/layout/dist_matrix.hpp#L85) · [L91](../../../../include/catccos/layout/dist_matrix.hpp#L91) · `Catccos::layout`

### Description

Preserve parent strides and return a 3D or 2D submatrix layout.

### Declaration

```cpp
constexpr DistRowMajor GetTileLayout(DistMatrixCoord const& shape) const;
Catlass::layout::RowMajor GetTileLayout(Catlass::MatrixCoord const& shape) const;
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `shape` | `DistMatrixCoord const&` | Input | [submatrix rows, submatrix columns, ranks] (three uint32_t values). Retains all original strides. |
| `shape` | `Catlass::MatrixCoord const&` | Input | [submatrix rows, submatrix columns] (two uint32_t values). Selects a single-rank block and keeps row and column strides. |

### Output A 3D shape returns DistRowMajor with all strides. A 2D shape returns Catlass::layout::RowMajor with row and column strides

### Constraints

Only changes the view extents. No data moves. Calculate the submatrix base offset separately.

### Example

```cpp
// Create a 2D view of the valid tail with the parent row stride.
Catccos::layout::DistRowMajor layout(128, 256, 2);
auto tile = layout.GetTileLayout(Catlass::MatrixCoord{32, 64});
```

**Related APIs** [`DistRowMajor::GetOffset`](#distrowmajorgetoffset)

## `DistRowMajor::shape`

**Source** [`dist_matrix.hpp` L97](../../../../include/catccos/layout/dist_matrix.hpp#L97) · [L100](../../../../include/catccos/layout/dist_matrix.hpp#L100) · [L103](../../../../include/catccos/layout/dist_matrix.hpp#L103) · [L106](../../../../include/catccos/layout/dist_matrix.hpp#L106) · `Catccos::layout`

### Description

Read or modify the full shape or one extent.

### Declaration

```cpp
Shape shape() const;
Shape& shape();
typename Shape::Index shape(int idx) const;
typename Shape::Index& shape(int idx);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `idx` | `int` | Input | Dimension 0, 1 or 2 for rows, columns or ranks. |

### Output Without idx, return Shape [rows per rank, columns per rank, ranks] (three uint32_t values). With idx, return the corresponding uint32_t component. Const objects return a copy and mutable objects a reference

### Constraints

Changing shape leaves other fields unchanged. Keep the shape, strides and storage capacity consistent.

### Example

```cpp
// Query the logical width in a distributed layout.
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto columns = layout.shape(1);  // 8
```

## `DistRowMajor::stride`

**Source** [`dist_matrix.hpp` L109](../../../../include/catccos/layout/dist_matrix.hpp#L109) · [L112](../../../../include/catccos/layout/dist_matrix.hpp#L112) · [L115](../../../../include/catccos/layout/dist_matrix.hpp#L115) · [L118](../../../../include/catccos/layout/dist_matrix.hpp#L118) · `Catccos::layout`

### Description

Read or modify all strides or one stride.

### Declaration

```cpp
Stride stride() const;
Stride& stride();
typename Stride::Index stride(int idx) const;
typename Stride::Index& stride(int idx);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `idx` | `int` | Input | Dimension 0, 1 or 2 for the row, column or rank stride, in elements. |

### Output Without idx, return Stride [row stride, column stride, rank stride] (three int64_t values in elements). With idx, return the corresponding int64_t component. Const objects return a copy and mutable objects a reference

### Constraints

Changing stride leaves other fields unchanged. Keep the shape, strides and storage capacity consistent.

### Example

```cpp
// Get the distance in elements between adjacent rank regions.
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto peerStride = layout.stride(2);  // 32
```

## Capacity DistRowMajor

**Source** [`dist_matrix.hpp` L126](../../../../include/catccos/layout/dist_matrix.hpp#L126) · Function specialization · `Catccos::layout`

### Description

Calculate storage including row padding and gaps between ranks.

Explicit specialization of `Catccos::layout::Capacity<Layout>` using the rank stride.

### Declaration

```cpp
template <>
CATLASS_HOST_DEVICE constexpr int64_t Capacity<DistRowMajor>(
    DistRowMajor const& layout);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `layout` | `DistRowMajor const&` | Input | Layout whose rank stride includes all storage for one rank. |

Referenced by [AllToAllV Grouped MatMul](../dgemm/kernel/alltoallv_grouped_matmul.md) · [AllToAllV Grouped MatMul](../dgemm/kernel/ascend950_alltoallv_grouped_matmul.md) · [MatMul AllToAll](../dgemm/kernel/ascend950_matmul_alltoall.md) · [MXFP8 MatMul AllToAll (split M)](../dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.md) · [MXFP8 MatMul AllToAll (split N)](../dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md)

### Output int64_t. Returns layout.shape(2) × layout.stride(2) in elements

### Constraints

The element count includes padding in the rank stride. Convert to bytes using the element bit width before allocating.

### Example

```cpp
// Calculate the capacity for a contiguous row-major layout on two ranks.
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto elements = Catccos::layout::Capacity(layout);  // 64
```

**Related APIs** [`DistRowMajor::MakeAlignedLayout`](#distrowmajormakealignedlayout)
