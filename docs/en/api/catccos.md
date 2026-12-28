# Coordinate and Layout Utilities

[简体中文](../../zh/api/catccos.md)

> [Source](../../../include/catccos/catccos.hpp) · [Component index](README.md) · [CATCCOS API List](README.md)

## Overview

`Catccos` provides coordinate arithmetic and task mapping. `Catccos::layout` provides `Capacity` and `AffineRankN`. `Catccos::Padding` provides matrix padding.

**Operators** AllGather MatMul, QuantMatmul AllToAll and others · **Model** General

On a 4 × 4 grid, `MatrixSwizzle<2, 0>` visits two rows of one column before moving right. The next group moves left. See [matrix traversal](../design/swizzle.md).

**Inheritance** `MatrixSwizzle`, `CommSwizzle`, `layout::AffineRankN` and `Padding::PaddingHelper` are independent struct templates with no explicit base. Coordinate functions accept CATLASS coordinates directly.

## API Index

| API | Description |
| --- | --- |
| [`Numel`](#numel) | Multiply the extents of all dimensions to get the logical element count. |
| [`Dot`](#dot) | Multiply each coordinate by its stride, sum the products and add the initial offset. |
| [`Min`](#min) | Return the smaller scalar or take the minimum in each dimension. |
| [`Max`](#max) | Return the larger scalar or take the maximum in each dimension. |
| [`ClipSub`](#clipsub) | Calculate `max(lhs - rhs, 0)` for scalars or for each coordinate component. |
| [`MatrixSwizzle::GetCoord`](#matrixswizzlegetcoord) | Map a linear task ID to the block coordinates. |
| [`CommSwizzle::GetCoord`](#commswizzlegetcoord) | Map a task ID to a block row, a block column and a rank ID. |
| [`Capacity`](#capacity) | Calculate layout capacity including gaps between rows or columns. |
| [`AffineRankN`](#affinerankn) | Build an N-dimensional affine layout from per-dimension strides. |
| [`AffineRankN::Packed`](#affineranknpacked) | Build a contiguous layout from dimension extents. |
| [`AffineRankN::operator()`](#affineranknoperator) | Convert coordinates to a linear offset using per-dimension strides. |
| [`GetWorkspaceLen`](#getworkspacelen) | Round each matrix extent up to its block size and return the workspace size in elements. |
| [`IsNeedPadding`](#isneedpadding) | Use the row or column stride to decide whether to pad the matrix. |
| [`PaddingHelper::GetLayoutW`](#paddinghelpergetlayoutw) | Return the padded layout if `PADDING` is `true`. Otherwise use the original dimensions. |
| [`SetTimerBuffer`](#settimerbuffer) | Set the address for device timing results. |
| [`GetTimerBuffer`](#gettimerbuffer) | Get the current timing buffer. |

## Template Parameters

### [`MatrixSwizzle`](../../../include/catccos/catccos.hpp#L124)

```cpp
template <uint32_t SWIZZLE_OFFSET = 1, uint32_t SWIZZLE_DIRECTION = 0>
struct MatrixSwizzle;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `SWIZZLE_OFFSET` | `uint32_t = 1` | Number of block rows or columns per group. Must be positive. |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | `0` groups rows and `1` groups columns. |

### [`CommSwizzle`](../../../include/catccos/catccos.hpp#L148)

```cpp
template <uint32_t SWIZZLE_DIRECTION = 0, bool IS_DETERMINISTIC = false>
struct CommSwizzle;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | Flatten the block grid. `0` groups flattened blocks and `1` groups ranks. |
| `IS_DETERMINISTIC` | `bool = false` | If `true`, keep the group size in `coreSplit[SWIZZLE_DIRECTION]` for the last group. Otherwise shrink it to the remaining count. |

### [`AffineRankN`](../../../include/catccos/catccos.hpp#L194)

```cpp
template <int RANK_, typename Index_ = int32_t>
struct AffineRankN;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `RANK_` | `int` | Number of dimensions. |
| `Index_` | `typename = int32_t` | Integer type of each coordinate component. |

### [`PaddingHelper`](../../../include/catccos/catccos.hpp#L257)

```cpp
template <class Type, bool PADDING>
struct PaddingHelper;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `Type` | `class` | Matrix type to check for padding, including its element type and layout. |
| `PADDING` | `bool` | Whether to use a padded workspace layout. |

## API Reference

### `Numel`

**Source** [`catccos.hpp` L67](../../../include/catccos/catccos.hpp#L67)

### Description

Multiply the extents of all dimensions to get the logical element count.

### Declaration

```cpp
template <typename Index, typename LongIndex, int RANK>
CATLASS_HOST_DEVICE LongIndex Numel(Catlass::Coord<RANK, Index, LongIndex> const& coord);
```

### Parameters

`RANK` is the number of dimensions, `Index` the extent type and `LongIndex` the product type.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `coord` | `Catlass::Coord<RANK, Index, LongIndex> const&` | `[x₀, …, xᵣ₋₁]` with `r = RANK` components of type `Index`. For capacity calculations, each component gives a dimension extent. |

### Constraints

Each component is an extent. The product must fit in `LongIndex`.

### Example

```cpp
// Count the elements in a 128 × 64 block.
auto elements = Catccos::Numel(Catlass::MakeCoord<uint32_t>(128, 64));  // 8192
```

### `Dot`

**Source** [`catccos.hpp` L78](../../../include/catccos/catccos.hpp#L78)

### Description

Multiply each coordinate by its stride, sum the products and add the initial offset.

### Declaration

```cpp
template <typename Index, typename LongIndex, int RANK>
CATLASS_HOST_DEVICE LongIndex Dot(
    Catlass::Coord<RANK, Index> const& coord, Catlass::Coord<RANK, LongIndex> const& stride,
    LongIndex accumulator = {});
```

### Parameters

`RANK` is the number of dimensions, `Index` the coordinate type and `LongIndex` the stride and accumulator type.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `coord` | `Catlass::Coord<RANK, Index> const&` | `[x₀, …, xᵣ₋₁]` with `r = RANK` indices of type `Index` in stride order. |
| `stride` | `Catlass::Coord<RANK, LongIndex> const&` | `[s₀, …, sᵣ₋₁]` with `r = RANK` strides of type `LongIndex`. Each stride is the offset between adjacent elements along one dimension. |
| `accumulator` | `LongIndex = {}` | Initial offset added to the dot product. |

### Constraints

Coordinates and strides must have the same number of dimensions. Strides and the initial offset must use the same units.

### Example

```cpp
// Calculate the element offset with row stride 8 and column stride 1.
auto pos = Catlass::MakeCoord<uint32_t>(2, 3);
auto stride = Catlass::MakeCoord<int64_t>(8, 1);
auto offset = Catccos::Dot(pos, stride);  // 19
```

### `Min`

**Source** [`catccos.hpp` L87](../../../include/catccos/catccos.hpp#L87) · [L93](../../../include/catccos/catccos.hpp#L93)

### Description

Return the smaller scalar or take the minimum in each dimension.

### Declaration

```cpp
template <class T>
CATLASS_HOST_DEVICE constexpr auto Min(T const& lhs, T const& rhs);
template <typename Index, int RANK>
CATLASS_HOST_DEVICE constexpr auto Min(
    Catlass::Coord<RANK, Index> const& lhs, Catlass::Coord<RANK, Index> const& rhs);
```

### Parameters

`T` is the operand type. In coordinate overloads, `Index` is the component type and `RANK` the number of dimensions.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `lhs` | `T const&` | Left operand. |
| `rhs` | `T const&` | Right operand. |
| `lhs` | `Catlass::Coord<RANK, Index> const&` | Left operand `[x₀, …, xᵣ₋₁]` with `r = RANK` components of type `Index`. |
| `rhs` | `Catlass::Coord<RANK, Index> const&` | Right operand `[x₀, …, xᵣ₋₁]` with `r = RANK` components of type `Index`. |

### Constraints

Use the same operand type. Coordinate overloads compare matching dimensions separately.

### Example

```cpp
// Clip the final block to the remaining 37 rows.
auto rows = Catccos::Min(128U, 37U);  // 37
```

### `Max`

**Source** [`catccos.hpp` L103](../../../include/catccos/catccos.hpp#L103) · [L109](../../../include/catccos/catccos.hpp#L109)

### Description

Return the larger scalar or take the maximum in each dimension.

### Declaration

```cpp
template <class T>
CATLASS_HOST_DEVICE constexpr auto Max(T const& lhs, T const& rhs);
template <typename Index, int RANK>
CATLASS_HOST_DEVICE constexpr auto Max(
    Catlass::Coord<RANK, Index> const& lhs, Catlass::Coord<RANK, Index> const& rhs);
```

### Parameters

`T` is the operand type. In coordinate overloads, `Index` is the component type and `RANK` the number of dimensions.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `lhs` | `T const&` | Left operand. |
| `rhs` | `T const&` | Right operand. |
| `lhs` | `Catlass::Coord<RANK, Index> const&` | Left operand `[x₀, …, xᵣ₋₁]` with `r = RANK` components of type `Index`. |
| `rhs` | `Catlass::Coord<RANK, Index> const&` | Right operand `[x₀, …, xᵣ₋₁]` with `r = RANK` components of type `Index`. |

### Constraints

Use the same operand type. Coordinate overloads take the larger value in each dimension.

### Example

```cpp
// Reserve at least one row of temporary storage.
auto rows = Catccos::Max(1U, validRows);
```

### `ClipSub`

**Source** [`catccos.hpp` L119](../../../include/catccos/catccos.hpp#L119)

### Description

Calculate `max(lhs - rhs, 0)` for scalars or for each coordinate component.

### Declaration

```cpp
template <class T>
CATLASS_HOST_DEVICE constexpr auto ClipSub(T const& lhs, T const& rhs);
```

### Parameters

`T` is a scalar or a coordinate type that supports componentwise operations.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `lhs` | `T const&` | Left operand. |
| `rhs` | `T const&` | Right operand. |

### Constraints

Use the same supported type for both operands. Negative differences become zero.

### Example

```cpp
// Assign zero valid rows to a core past the last row.
auto remain = Catccos::ClipSub(96U, 128U);  // 0
```

### `MatrixSwizzle::GetCoord`

**Source** [`catccos.hpp` L126](../../../include/catccos/catccos.hpp#L126)

### Description

Map a linear task ID to the block coordinates.

Returns `[row, column]` with two `uint32_t` components.

### Declaration

```cpp
CATLASS_DEVICE static Catlass::MatrixCoord GetCoord(
    Catlass::MatrixCoord const& gridShape, uint32_t loopIdx);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `gridShape` | `Catlass::MatrixCoord const&` | `[row, column]` gives the number of block rows and columns as two `uint32_t` values. |
| `loopIdx` | `uint32_t` | Zero-based linear task index. |

### Constraints

Use a positive group size and direction 0 or 1. `loopIdx` must be less than the number of blocks in the grid.

### Example

```cpp
// Locate block 3 on a 4 × 8 grid.
auto block = Catccos::MatrixSwizzle<2, 0>::GetCoord({4, 8}, 3);
```

### `CommSwizzle::GetCoord`

**Source** [`catccos.hpp` L150](../../../include/catccos/catccos.hpp#L150)

### Description

Map a task ID to a block row, a block column and a rank ID.

Returns `[row, column, rank]` with three `uint32_t` components.

### Declaration

```cpp
CATLASS_DEVICE static DistMatrixCoord GetCoord(
    DistMatrixCoord const& gridShape, Catlass::MatrixCoord const& coreSplit, uint32_t loopIdx);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `gridShape` | `DistMatrixCoord const&` | `[row, column, rank]` gives the grid size as three `uint32_t` values. The first two count blocks and the last counts ranks. |
| `coreSplit` | `Catlass::MatrixCoord const&` | `[row, column]` gives the core count along each dimension as two `uint32_t` values. |
| `loopIdx` | `uint32_t` | Zero-based linear task index. |

### Constraints

Both core counts, the rank count and the block columns per rank must be positive. Use direction 0 or 1 and zero-based task IDs.

### Example

```cpp
// Map a two-rank communication task to its block row, block column and peer.
auto part = Catccos::CommSwizzle<0>::GetCoord({4, 8, 2}, {2, 2}, 3);
```

### `Capacity`

**Source** [`catccos.hpp` L183](../../../include/catccos/catccos.hpp#L183)

### Description

Return storage capacity in elements. Row-major layouts use `shape(0) × stride(0)` and column-major layouts use `shape(1) × stride(1)`. See [DistRowMajor](layout/dist_matrix.md) for distributed layouts.

### Declaration

```cpp
template <class Layout>
CATLASS_HOST_DEVICE constexpr int64_t Capacity(Layout const& layout);
```

### Parameters

`Layout` specifies matrix storage order.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `layout` | `Layout const&` | Shape and strides of the tensor or shared region. |

### Constraints

The general implementation accepts `RowMajor` and `ColumnMajor`. The element count includes stride padding.

### Example

```cpp
// Get the row-major input size including row padding.
auto elements = Catccos::layout::Capacity(Catlass::layout::RowMajor(4, 8));
```

### `AffineRankN`

**Source** [`catccos.hpp` L207](../../../include/catccos/catccos.hpp#L207)

### Description

Build an N-dimensional affine layout from per-dimension strides.

### Declaration

```cpp
CATLASS_HOST_DEVICE AffineRankN(Stride const& stride = Stride());
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `stride` | `Stride const& = Stride()` | `[s₀, …, sᵣ₋₁]` contains `r = RANK` strides of type `int64_t`. Each stride is the offset between adjacent elements along one dimension. |

### Constraints

`RANK_` must be positive. Supply a stride for each dimension when constructing explicitly.

### Example

```cpp
// Build a 2D layout with eight elements per row and unit column stride.
using Layout = Catccos::layout::AffineRankN<2>;
Layout layout(Catlass::MakeCoord<int64_t>(8, 1));
```

### `AffineRankN::Packed`

**Source** [`catccos.hpp` L210](../../../include/catccos/catccos.hpp#L210)

### Description

Build a contiguous layout from the extents with a unit stride in the last dimension.

### Declaration

```cpp
CATLASS_HOST_DEVICE static AffineRankN Packed(TensorCoord const& extent);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `extent` | `TensorCoord const&` | `[x₀, …, xᵣ₋₁]` contains `r = RANK` extents of type `Index` (default `int32_t`). |

### Constraints

The shape must have `RANK_` dimensions. Each stride is the product of the subsequent extents, with a final stride of 1.

### Example

```cpp
// Derive a contiguous layout for a 4 × 8 matrix.
using Layout = Catccos::layout::AffineRankN<2>;
auto layout = Layout::Packed(Catlass::MakeCoord<int32_t>(4, 8));
```

### `AffineRankN::operator()`

**Source** [`catccos.hpp` L223](../../../include/catccos/catccos.hpp#L223)

### Description

Convert coordinates to a linear offset using per-dimension strides.

### Declaration

```cpp
CATLASS_HOST_DEVICE LongIndex operator()(TensorCoord const& coord) const;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `coord` | `TensorCoord const&` | `[x₀, …, xᵣ₋₁]` contains `r = RANK` indices of type `Index` (default `int32_t`) in the order of the supplied strides. |

### Constraints

Only computes the dot product of coordinates and strides. Check all indices before calling.

### Example

```cpp
// Locate the element at row 2, column 3.
using Layout = Catccos::layout::AffineRankN<2>;
auto layout = Layout::Packed(Catlass::MakeCoord<int32_t>(4, 8));
auto offset = layout(Catlass::MakeCoord<int32_t>(2, 3));  // 19
```

### `GetWorkspaceLen`

**Source** [`catccos.hpp` L231](../../../include/catccos/catccos.hpp#L231)

### Description

Round each matrix extent up to its block size and return the workspace size in elements.

### Declaration

```cpp
template <class Layout>
size_t GetWorkspaceLen(Layout layout, size_t blockRows, size_t blockCols);
```

### Parameters

`Layout` must provide both matrix extents.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `layout` | `Layout` | Shape and strides of the tensor or shared region. |
| `blockRows` | `size_t` | Row alignment. Must be positive. |
| `blockCols` | `size_t` | Column alignment. Must be positive. |

### Constraints

Both block extents must be positive. Use the element bit width to convert the result to bytes.

### Example

```cpp
// Calculate the padded size of a 129 × 63 matrix for 128 × 64 blocks.
auto elements = Catccos::Padding::GetWorkspaceLen(
    Catlass::layout::RowMajor(129, 63), 128, 64);  // 16384
```

### `IsNeedPadding`

**Source** [`catccos.hpp` L238](../../../include/catccos/catccos.hpp#L238) · [L248](../../../include/catccos/catccos.hpp#L248)

### Description

Check `stride(0)` for row-major layouts or `stride(1)` for column-major layouts. Return `true` when the stride is at least 65536 or is not divisible by `align`.

### Declaration

```cpp
CATLASS_HOST_DEVICE bool IsNeedPadding(Catlass::layout::RowMajor layout, uint32_t align);
CATLASS_HOST_DEVICE bool IsNeedPadding(Catlass::layout::ColumnMajor layout, uint32_t align);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `layout` | `Catlass::layout::RowMajor` | Row-major layout. Check the distance between row starts in elements. |
| `align` | `uint32_t` | Stride alignment in elements. Must be positive. |
| `layout` | `Catlass::layout::ColumnMajor` | Column-major layout. Check the distance between column starts in elements. |

### Constraints

`align` must be positive. A stride of at least 65536 elements always returns `true`.

### Example

```cpp
// Check whether the row stride is a multiple of 16 elements.
bool pad = Catccos::Padding::IsNeedPadding(Catlass::layout::RowMajor(8, 17), 16);
```

### `PaddingHelper::GetLayoutW`

**Source** [`catccos.hpp` L274](../../../include/catccos/catccos.hpp#L274)

### Description

Return the padded layout if `PADDING` is `true`. Otherwise use the original dimensions.

### Declaration

```cpp
CATLASS_DEVICE static LayoutW GetLayoutW(uint32_t a, uint32_t b, uint32_t padA, uint32_t padB);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `a` | `uint32_t` | Original row count. |
| `b` | `uint32_t` | Original column count. |
| `padA` | `uint32_t` | Row padding argument, passed to the padded layout only when `PADDING` is `true`. |
| `padB` | `uint32_t` | Column padding argument, passed to the padded layout only when `PADDING` is `true`. |

### Constraints

`Type` must provide `Layout` and `Element`. Only use `padA` and `padB` if `PADDING` is true.

### Example

```cpp
// Choose a workspace layout for padded input A.
auto layout = Catccos::Padding::PaddingHelper<AType, true>::GetLayoutW(m, k, padM, padK);
```

### `SetTimerBuffer`

**Source** [`catccos.hpp` L290](../../../include/catccos/catccos.hpp#L290)

### Description

Set the address for device timing results.

### Declaration

```cpp
CATLASS_DEVICE void SetTimerBuffer(__gm__ uint8_t* timerBuffer);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `timerBuffer` | `__gm__ uint8_t*` | Device address of the timing buffer. |

### Constraints

Keep the device address valid throughout use. The current block stores the pointer.

### Example

```cpp
// Set the timing buffer for this block at kernel entry.
Catccos::SetTimerBuffer(ptrTimer);
```

### `GetTimerBuffer`

**Source** [`catccos.hpp` L292](../../../include/catccos/catccos.hpp#L292)

### Description

Get the current timing buffer.

### Declaration

```cpp
CATLASS_DEVICE __gm__ uint8_t* GetTimerBuffer();
```

### Parameters

No explicit parameters.

### Constraints

Returns only the address stored in this block. Check the pointer before use if timing is disabled or no address was set.

### Example

```cpp
// Get the timing buffer configured for this block.
auto* timer = Catccos::GetTimerBuffer();
```

## Examples and Source Code

- [`allgather_matmul`](../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

For more examples, see the [operator list](../operators.md).
