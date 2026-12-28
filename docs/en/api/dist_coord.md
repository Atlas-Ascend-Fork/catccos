# DistMatrixCoord / DistGemmCoord

[简体中文](../../zh/api/dist_coord.md)

> [Source](../../../include/catccos/dist_coord.hpp) · [Component index](README.md) · [CATCCOS API List](README.md)

## Overview

Locate a distributed matrix block by row, column and rank.

**Operators** Hierarchical AllToAll, AllGather MatMul and others · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`DistMatrixCoord`](#distmatrixcoord) | Describe a distributed matrix by row, column and rank. Extract local coordinates or check bounds. |
| [`DistGemmCoord`](#distgemmcoord) | Describe matrix multiplication by M, N, K and rank. Extract the coordinates for A, B and C. |

### DistMatrixCoord · 5 member functions

| API | Description |
| --- | --- |
| [`row()`](#distmatrixcoordrow) | Read or change the row. |
| [`column()`](#distmatrixcoordcolumn) | Read or change the column. |
| [`rank()`](#distmatrixcoordrank) | Read or change the rank component. |
| [`GetCoordInRank()`](#distmatrixcoordgetcoordinrank) | Drop the rank component to get the local row and column. |
| [`IsOverflow()`](#distmatrixcoordisoverflow) | Check whether the row, column or rank is out of bounds. |

### DistGemmCoord · 8 member functions

| API | Description |
| --- | --- |
| [`m()`](#distgemmcoordm) | Read or change M. |
| [`n()`](#distgemmcoordn) | Read or change N. |
| [`k()`](#distgemmcoordk) | Read or change K. |
| [`rank()`](#distgemmcoordrank) | Read or change the rank component. |
| [`GetCoordMN()`](#distgemmcoordgetcoordmn) | Get the row and column of output C. |
| [`GetCoordMK()`](#distgemmcoordgetcoordmk) | Get the row and column of left operand A. |
| [`GetCoordKN()`](#distgemmcoordgetcoordkn) | Get the row and column of right operand B. |
| [`GetCoordMNK()`](#distgemmcoordgetcoordmnk) | Drop the rank component and keep the three local GEMM dimensions. |

## `DistMatrixCoord`

**Source** [`dist_coord.hpp` L23](../../../include/catccos/dist_coord.hpp#L23) · [L31](../../../include/catccos/dist_coord.hpp#L31) · [L34](../../../include/catccos/dist_coord.hpp#L34) · [L37](../../../include/catccos/dist_coord.hpp#L37) · [L40](../../../include/catccos/dist_coord.hpp#L40) · `Catccos`

### Description

Describe a distributed matrix by row, column and rank. Extract local coordinates or check bounds.

**Inheritance** Non-template struct publicly derived from `Catlass::Coord<3, uint32_t>`. The components are row, column and rank.

### Declaration

```cpp
struct DistMatrixCoord : public Catlass::Coord<3, uint32_t> {
    using Index = uint32_t;
    using Base = Catlass::Coord<3, Index>;

    // Default constructor. Set the three components before use.
    DistMatrixCoord() = default;
    // Copy an existing 3D coordinate.
    DistMatrixCoord(Base const& coord);
    // Construct from row, column and rank, in that order.
    DistMatrixCoord(Index row, Index column, Index rank);
    // Append rank to the row and column of matrixCoord.
    DistMatrixCoord(Catlass::Coord<2, Index> matrixCoord, Index rank);
    // See the remaining members below.
};
```

### Parameters

**Type aliases** Index is uint32_t and Base is `Catlass::Coord<3, uint32_t>`. Select arguments by constructor.

**Constructor parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `row` | `Index` | Row index for a position or row count for a shape. |
| `column` | `Index` | Column index for a position or column count for a shape. |
| `rank` | `Index` | Zero-based rank ID for an element or block, or the rank count RankSize for a shape. |
| `coord` | `Base const&` | [row, column, rank] (three uint32_t values). Copy the row, column and rank indices for a position or their respective counts for a shape. |
| `matrixCoord` | `Catlass::Coord<2, Index>` | [row, column] (two uint32_t values). Supply the local row and column, then pass rank as the third component. |

### Output DistMatrixCoord [row, column, rank] (three uint32_t values) in row, column and rank order

### Constraints

Use zero-based indices for addressing. Set valid coordinates after default construction.

### Example

**AllGather MatMul** · An AIV locates the local block and the destination rank

The scheduler returns three block indices. The row and column locate the data in local A. The rank identifies the destination.

```cpp
// Local rank 0. [block row, block column, destination rank] = [3, 5, 1], all zero-based.
Catccos::DistMatrixCoord commBlockCoord{3, 5, 1};
auto peer = commBlockCoord.rank();             // Destination rank 1.
auto block = commBlockCoord.GetCoordInRank();  // Extract the local block indices [3, 5].

// For block shape [128, 64], the local origin is [3 × 128, 5 × 64] = [384, 320].
auto offset = commScheduler.GetBlockOffsetInRank(block);
```

**Source locations** [Block and rank selection at L365](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L365)

## `DistMatrixCoord::row()`

**Source** [`dist_coord.hpp` L45](../../../include/catccos/dist_coord.hpp#L45) · [L48](../../../include/catccos/dist_coord.hpp#L48) · `Catccos::DistMatrixCoord`

### Description

Read or change the row.

### Declaration

```cpp
Index const& row() const;
Index& row();
```

### Parameters

No explicit arguments. Accesses the row component.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract the row when tiling a matrix.
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.row();
```

## `DistMatrixCoord::column()`

**Source** [`dist_coord.hpp` L51](../../../include/catccos/dist_coord.hpp#L51) · [L54](../../../include/catccos/dist_coord.hpp#L54) · `Catccos::DistMatrixCoord`

### Description

Read or change the column.

### Declaration

```cpp
Index const& column() const;
Index& column();
```

### Parameters

No explicit arguments. Accesses the column component.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract the column when tiling a matrix.
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.column();
```

## `DistMatrixCoord::rank()`

**Source** [`dist_coord.hpp` L57](../../../include/catccos/dist_coord.hpp#L57) · [L60](../../../include/catccos/dist_coord.hpp#L60) · `Catccos::DistMatrixCoord`

### Description

Read or change the rank component.

### Declaration

```cpp
Index const& rank() const;
Index& rank();
```

### Parameters

No explicit arguments. Accesses the rank component.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract the source rank when tiling a matrix.
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.rank();
```

## `DistMatrixCoord::GetCoordInRank()`

**Source** [`dist_coord.hpp` L63](../../../include/catccos/dist_coord.hpp#L63) · `Catccos::DistMatrixCoord`

### Description

Drop the rank component to get the local row and column.

### Declaration

```cpp
auto GetCoordInRank() const;
```

### Parameters

No explicit arguments. Reads the current coordinate.

### Output Returns `Catlass::Coord<2, uint32_t>` [row, column] (two uint32_t values), omitting the rank

### Constraints

Save `rank()` separately when addressing another rank.

### Example

```cpp
// Extract the local row and column when tiling a matrix.
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.GetCoordInRank();
```

## `DistMatrixCoord::IsOverflow()`

**Source** [`dist_coord.hpp` L66](../../../include/catccos/dist_coord.hpp#L66) · `Catccos::DistMatrixCoord`

### Description

Check whether the row, column or rank is out of bounds.

### Declaration

```cpp
bool IsOverflow(DistMatrixCoord const& bound) const;
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `bound` | `DistMatrixCoord const&` | Input | [rows, columns, ranks] (three uint32_t values). All bounds are exclusive. For block indices use the number of blocks in each dimension. |

### Output bool. Returns true if any component reaches or exceeds its bound, otherwise false

### Constraints

Use the same units for each coordinate and its exclusive upper bound in `bound`.

### Example

**MatMul ReduceScatter** · An AIV skips padding tasks

Deterministic scheduling rounds the task count up to a multiple of the core count. GetBlockOffset filters out empty blocks before calculating addresses.

```cpp
// [block rows, block columns, ranks] = [2, 3, 4]. Each index starts at zero and excludes the upper bound.
Catccos::DistMatrixCoord loops{2, 3, 4};
Catccos::DistMatrixCoord block{1, 2, 3};
bool valid = !block.IsOverflow(loops);  // true. [1, 2, 3] is the last valid block.

// Padding six tasks per rank to eight adds block row 2, which is out of range.
Catccos::DistMatrixCoord padding{2, 0, 3};
bool skip = padding.IsOverflow(loops);  // true. The scheduler reports an invalid position.
```

**Source locations** [Scheduler check at L167](../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L167) · [Operator call at L306](../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L306)

## `DistGemmCoord`

**Source** [`dist_coord.hpp` L72](../../../include/catccos/dist_coord.hpp#L72) · [L81](../../../include/catccos/dist_coord.hpp#L81) · [L84](../../../include/catccos/dist_coord.hpp#L84) · [L87](../../../include/catccos/dist_coord.hpp#L87) · `Catccos`

### Description

Describe matrix multiplication by M, N, K and rank. Extract the coordinates for A, B and C.

**Inheritance** Non-template struct publicly derived from `Catlass::Coord<4, uint32_t>`. Components are ordered as `[M, N, K, rank]`.

### Declaration

```cpp
struct DistGemmCoord : public Catlass::Coord<4, uint32_t> {
    using Index = uint32_t;
    using Base = Catlass::Coord<4, Index>;

    // Default constructor. Set the four components before use.
    DistGemmCoord() = default;
    // Copy an existing 4D coordinate.
    DistGemmCoord(Base const& coord);
    // Construct from M, N, K and rank.
    DistGemmCoord(Index m, Index n, Index k, Index rank);
    // See the remaining members below.
};
```

### Parameters

**Type aliases** Index is uint32_t and Base is `Catlass::Coord<4, uint32_t>`. Select arguments by constructor.

**Constructor parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `m` | `Index` | Row dimension of A and output C. |
| `n` | `Index` | Column dimension of B and output C. |
| `k` | `Index` | Column dimension of A and row dimension of B, shared by both operands. |
| `rank` | `Index` | Source count for a shape or source index for a task. If the local product is computed separately, skip the local rank when mapping the source index to a rank ID. |
| `coord` | `Base const&` | [M, N, K, rank] (four uint32_t values). M indexes rows in A and C, N indexes columns in B and C, K is shared by A and B, and rank identifies the rank dimension. |

### Output DistGemmCoord [M, N, K, rank] (four uint32_t values) for output rows, output columns, the shared dimension and rank

### Constraints

Construct in `M, N, K, rank` order. The last component gives the rank ID for a task or the number of participating ranks for a shape.

### Example

**AllGather MatMul** · An AIC locates A, B and C for one matrix product

The AIC reads gathered A and local B and writes to the source rank's shard of C. Each matrix uses a different pair of dimensions.

```cpp
// [M offset, N offset, K offset, source index] = [128, 256, 0, 1]. Source numbering skips the local rank.
Catccos::DistGemmCoord blockOffset{128, 256, 0, 1};

// Map the source to a rank, then add offsets within the receive slot of A and the output shard of C.
auto offsetA = commOffsetA + blockOffset.GetCoordMK();  // Offset A by [128, 0].
auto offsetB = blockOffset.GetCoordKN();                // Read B at [0, 256].
auto offsetC = commOffsetC + blockOffset.GetCoordMN();  // Offset C by [128, 256].
```

**Source locations** [Compute block addressing at L279](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L279)

## `DistGemmCoord::m()`

**Source** [`dist_coord.hpp` L90](../../../include/catccos/dist_coord.hpp#L90) · [L102](../../../include/catccos/dist_coord.hpp#L102) · `Catccos::DistGemmCoord`

### Description

Read or change M.

### Declaration

```cpp
Index const& m() const;
Index& m();
```

### Parameters

No explicit arguments. Accesses M.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract M when tiling a matrix.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.m();
```

## `DistGemmCoord::n()`

**Source** [`dist_coord.hpp` L93](../../../include/catccos/dist_coord.hpp#L93) · [L105](../../../include/catccos/dist_coord.hpp#L105) · `Catccos::DistGemmCoord`

### Description

Read or change N.

### Declaration

```cpp
Index const& n() const;
Index& n();
```

### Parameters

No explicit arguments. Accesses N.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract N when tiling a matrix.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.n();
```

## `DistGemmCoord::k()`

**Source** [`dist_coord.hpp` L96](../../../include/catccos/dist_coord.hpp#L96) · [L108](../../../include/catccos/dist_coord.hpp#L108) · `Catccos::DistGemmCoord`

### Description

Read or change K.

### Declaration

```cpp
Index const& k() const;
Index& k();
```

### Parameters

No explicit arguments. Accesses K.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract K when tiling a matrix.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.k();
```

## `DistGemmCoord::rank()`

**Source** [`dist_coord.hpp` L99](../../../include/catccos/dist_coord.hpp#L99) · [L111](../../../include/catccos/dist_coord.hpp#L111) · `Catccos::DistGemmCoord`

### Description

Read or change the rank component.

### Declaration

```cpp
Index const& rank() const;
Index& rank();
```

### Parameters

No explicit arguments. Accesses the rank component.

### Output Returns Index const& for a const object or Index& for a mutable object. Index is uint32_t. Writing through the reference updates the coordinate

### Constraints

A mutable object returns a writable reference. The reference is valid only during the coordinate object's lifetime.

### Example

```cpp
// Extract the source rank when tiling a matrix.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.rank();
```

## `DistGemmCoord::GetCoordMN()`

**Source** [`dist_coord.hpp` L114](../../../include/catccos/dist_coord.hpp#L114) · `Catccos::DistGemmCoord`

### Description

Get the row and column of output C.

### Declaration

```cpp
auto GetCoordMN() const;
```

### Parameters

No explicit arguments. Reads the current coordinate.

### Output Returns `Catlass::Coord<2, uint32_t>` [M, N] (two uint32_t values) for the rows and columns of C

### Constraints

Save `rank()` separately when addressing another rank.

### Example

```cpp
// Get the row and column extents of C when tiling.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordMN();
```

## `DistGemmCoord::GetCoordMK()`

**Source** [`dist_coord.hpp` L117](../../../include/catccos/dist_coord.hpp#L117) · `Catccos::DistGemmCoord`

### Description

Get the row and column of left operand A.

### Declaration

```cpp
auto GetCoordMK() const;
```

### Parameters

No explicit arguments. Reads the current coordinate.

### Output Returns `Catlass::Coord<2, uint32_t>` [M, K] (two uint32_t values) for the rows and columns of A

### Constraints

Save `rank()` separately when addressing another rank.

### Example

```cpp
// Get the row and column extents of A when tiling.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordMK();
```

## `DistGemmCoord::GetCoordKN()`

**Source** [`dist_coord.hpp` L120](../../../include/catccos/dist_coord.hpp#L120) · `Catccos::DistGemmCoord`

### Description

Get the row and column of right operand B.

### Declaration

```cpp
auto GetCoordKN() const;
```

### Parameters

No explicit arguments. Reads the current coordinate.

### Output Returns `Catlass::Coord<2, uint32_t>` [K, N] (two uint32_t values) for the rows and columns of B

### Constraints

Save `rank()` separately when addressing another rank.

### Example

```cpp
// Get the row and column extents of B when tiling.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordKN();
```

## `DistGemmCoord::GetCoordMNK()`

**Source** [`dist_coord.hpp` L123](../../../include/catccos/dist_coord.hpp#L123) · `Catccos::DistGemmCoord`

### Description

Drop the rank component and keep the three local GEMM dimensions.

### Declaration

```cpp
auto GetCoordMNK() const;
```

### Parameters

Referenced by [coordinates and padding](catccos.md) · [Hierarchical communication scheduling](comm/block/comm_block_hierarchical_swizzle.md) · [ReduceScatter scheduling](comm/block/comm_block_scheduler_reduce_scatter.md) · [Communication block assignment](comm/block/comm_block_swizzle.md) · [Expert input scheduling](dgemm/block/block_scheduler_alltoallv_allgather.md)

### Output Returns `Catlass::Coord<3, uint32_t>` [M, N, K] (three uint32_t values) for output rows, output columns and the shared dimension, omitting the rank

### Constraints

Save `rank()` separately when addressing another rank.

### Example

```cpp
// Extract the three local GEMM dimensions when tiling.
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordMNK();
```
