# SymmMatrixCoord

[简体中文](../../zh/api/symm_coord.md)

> [Source](../../../include/catccos/symm_coord.hpp) · [Component index](README.md) · [CATCCOS API List](README.md)

## Overview

Locate both ends of a communication block by row, column and local and remote rank IDs.

**Operators** Dispatch, AllToAllV Grouped MatMul and others · **Model** General

`[row, column, local, remote]` contains four `uint32_t` components. For example, `{8, 16, 0, 3}` describes a transfer between ranks 0 and 3 starting at row 8, column 16.

**Inheritance** `SymmMatrixCoord` is a non-template class publicly derived from `Catlass::Coord<4, uint32_t>`. Component order is `[row, column, local rank, peer rank]`.

See [`SymmMatrixCoord`](../../../include/catccos/symm_coord.hpp#L24). All components have type `uint32_t`.

## API Index

| API | Description |
| --- | --- |
| [`SymmMatrixCoord`](#symmmatrixcoord) | Construct a 4D coordinate containing row, column, local rank and peer rank. |
| [`row`](#row) | Return a reference to the row. A non-`const` object allows writes through it. |
| [`column`](#column) | Return a reference to the column. A non-`const` object allows writes through it. |
| [`local`](#local) | Return a reference to the local rank. A non-`const` object allows writes through it. |
| [`remote`](#remote) | Return a reference to the peer rank. A non-`const` object allows writes through it. |
| [`GetMatrixCoord`](#getmatrixcoord) | Extract the 2D matrix coordinate [row, column]. |
| [`GetLocalCoord`](#getlocalcoord) | Extract the 3D coordinate [row, column, local rank]. |
| [`GetRemoteCoord`](#getremotecoord) | Extract the 3D coordinate [row, column, peer rank]. |

## API Reference

### `SymmMatrixCoord`

**Source** [`symm_coord.hpp` L34](../../../include/catccos/symm_coord.hpp#L34) · [L37](../../../include/catccos/symm_coord.hpp#L37) · [L40](../../../include/catccos/symm_coord.hpp#L40) · [L45](../../../include/catccos/symm_coord.hpp#L45)

### Description

Construct a 4D coordinate containing row, column, local rank and peer rank.

### Declaration

```cpp
CATLASS_HOST_DEVICE SymmMatrixCoord() = default;
CATLASS_HOST_DEVICE SymmMatrixCoord(Base const& coord);
CATLASS_HOST_DEVICE SymmMatrixCoord(Index row, Index column, Index local, Index remote);
CATLASS_HOST_DEVICE SymmMatrixCoord(MatrixCoord const& coord, Index local, Index remote);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `coord` | `Base const&` | Copy the 4D coordinate `[row, column, local, remote]`. |
| `row` | `Index` | Zero-based matrix row. |
| `column` | `Index` | Zero-based matrix column. |
| `local` | `Index` | Zero-based local rank ID in the group. |
| `remote` | `Index` | Zero-based ID of the peer in the current group. |
| `coord` | `MatrixCoord const&` | Copy `[row, column]` (two `uint32_t` values). Supply `local` and `remote` separately. |

### Constraints

Measure rows and columns in the same units, either elements or blocks. Both rank IDs must be less than the group size.

### Example

```cpp
// Transfer a block between the same row and column on ranks 0 and 1.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
```

### `row`

**Source** [`symm_coord.hpp` L50](../../../include/catccos/symm_coord.hpp#L50) · [L53](../../../include/catccos/symm_coord.hpp#L53)

### Description

Return a reference to the row. A non-`const` object allows writes through it.

### Declaration

```cpp
CATLASS_HOST_DEVICE Index const& row() const;
CATLASS_HOST_DEVICE Index& row();
```

### Parameters

No explicit parameters.

### Constraints

The non-const overload returns a writable reference. Writing through it changes the original coordinate.

### Example

```cpp
// Extract the row of a communication block.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.row();
```

### `column`

**Source** [`symm_coord.hpp` L56](../../../include/catccos/symm_coord.hpp#L56) · [L59](../../../include/catccos/symm_coord.hpp#L59)

### Description

Return a reference to the column. A non-`const` object allows writes through it.

### Declaration

```cpp
CATLASS_HOST_DEVICE Index const& column() const;
CATLASS_HOST_DEVICE Index& column();
```

### Parameters

No explicit parameters.

### Constraints

The non-const overload returns a writable reference. Writing through it changes the original coordinate.

### Example

```cpp
// Extract the column of a communication block.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.column();
```

### `local`

**Source** [`symm_coord.hpp` L62](../../../include/catccos/symm_coord.hpp#L62) · [L65](../../../include/catccos/symm_coord.hpp#L65)

### Description

Return a reference to the local rank. A non-`const` object allows writes through it.

### Declaration

```cpp
CATLASS_HOST_DEVICE Index const& local() const;
CATLASS_HOST_DEVICE Index& local();
```

### Parameters

No explicit parameters.

### Constraints

The non-const overload returns a writable reference. Writing through it changes the original coordinate.

### Example

```cpp
// Extract the local rank of a communication block.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.local();
```

### `remote`

**Source** [`symm_coord.hpp` L68](../../../include/catccos/symm_coord.hpp#L68) · [L71](../../../include/catccos/symm_coord.hpp#L71)

### Description

Return a reference to the peer rank. A non-`const` object allows writes through it.

### Declaration

```cpp
CATLASS_HOST_DEVICE Index const& remote() const;
CATLASS_HOST_DEVICE Index& remote();
```

### Parameters

No explicit parameters.

### Constraints

The non-const overload returns a writable reference. Writing through it changes the original coordinate.

### Example

```cpp
// Extract the peer rank of a communication block.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.remote();
```

### `GetMatrixCoord`

**Source** [`symm_coord.hpp` L74](../../../include/catccos/symm_coord.hpp#L74)

### Description

Extract the 2D matrix coordinate [row, column].

### Declaration

```cpp
CATLASS_HOST_DEVICE auto GetMatrixCoord() const;
```

### Parameters

No explicit parameters.

### Constraints

Only extracts coordinates. No transfer starts.

### Example

```cpp
// Extract row and column without a rank.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.GetMatrixCoord();
```

### `GetLocalCoord`

**Source** [`symm_coord.hpp` L77](../../../include/catccos/symm_coord.hpp#L77)

### Description

Extract the 3D coordinate [row, column, local rank].

### Declaration

```cpp
CATLASS_HOST_DEVICE auto GetLocalCoord() const;
```

### Parameters

No explicit parameters.

### Constraints

Only extracts coordinates. No transfer starts.

### Example

```cpp
// Extract the 3D coordinate with the local rank.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.GetLocalCoord();
```

### `GetRemoteCoord`

**Source** [`symm_coord.hpp` L80](../../../include/catccos/symm_coord.hpp#L80)

### Description

Extract the 3D coordinate [row, column, peer rank].

### Declaration

```cpp
CATLASS_HOST_DEVICE auto GetRemoteCoord() const;
```

### Parameters

No explicit parameters.

### Constraints

Only extracts coordinates. No transfer starts.

### Example

```cpp
// Extract the 3D coordinate with the peer rank.
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.GetRemoteCoord();
```

Referenced by [AllToAllV AllGather scheduling](comm/block/comm_block_scheduler_alltoallv_allgather.md) · [Dispatch routing](comm/block/comm_block_scheduler_dispatch.md) · [ReduceScatter scheduling](comm/block/comm_block_scheduler_reduce_scatter.md) · [AllToAllV scheduling after reduction](comm/block/comm_block_scheduler_reducescatter_alltoallv.md) · [Grouped MatMul AllToAllV](dgemm/kernel/grouped_matmul_alltoallv.md)
