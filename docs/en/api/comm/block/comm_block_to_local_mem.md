# CommBlock (To Local Memory)

[简体中文](../../../../zh/api/comm/block/comm_block_to_local_mem.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that reads blocks from shared memory into the local output region.

**Operators** Retrieving results from shared memory · **Model** General

**Inheritance** Partial specialization of [`CommBlock`](comm_block.md) for `AtlasA2CommToLocalMem`. `Params` aliases `ParamsBase<IsDynamic>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlock`](#commblock) | Stores the shared layout and GEMM block mapping and prepares UB receive slots. |
| [`AllocEventID`](#alloceventid) | Allocates event IDs for the copy pipeline. |
| [`ReleaseEventID`](#releaseeventid) | Releases event IDs used by this block. |
| [`CommBlock::operator()`](#commblockoperator) | Reads the corresponding compute results from shared memory into local memory. |

## Template Parameters

```cpp
template <
    uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_, class TileRemoteCopy_,
    class TileSwizzle_, class GemmRemapper_>
class CommBlock<
    AtlasA2CommToLocalMem<UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_, TileSwizzle_,
    GemmRemapper_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L30)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Element type and layout of local matrix C, used here to receive data. |
| `DstType_` | `class` | Element type and layout of shared memory, used here to read data. |
| `BlockShape_` | `class` | Static row and column counts of the communication block. |
| `TileRemoteCopy_` | `class` | Remote read or write implementation for one tile. Determines the transfer direction. |
| `TileSwizzle_` | `class` | Tile traversal order within a block. |
| `GemmRemapper_` | `class` | Type mapping MatMul result coordinates to communication region coordinates. |

## Runtime Parameters

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L69)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `shmemPtr` | `__gm__ ElementDst* = nullptr` | Local base address of symmetric memory. |
| `shmemLayout` | `LayoutDst` | Shape and strides of the tensor or shared region. |
| `gemmRemapper` | `GemmRemapper` | Coordinate mapping between MatMul blocks and the communication buffer. |
| `blockShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `tileParams` | `TileParams` | Tile runtime parameters, including the dynamic valid shape. |

## API Reference

### `CommBlock`

**Source** [`comm_block_to_local_mem.hpp` L99](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L99) · `Catccos::Comm::Block`

### Description

Stores the shared layout and GEMM block mapping and prepares UB receive slots.

### Declaration

```cpp
CommBlock(Catlass::Arch::Resource<ArchTag>& resource, Params const& params);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `params` | `Params const&` | Configuration for this specialization. See Runtime Parameters for the fields. |

### Constraints

The shared address, shared matrix layout, and GEMM block mapping must match and remain valid until the copy completes.

### Example

```cpp
// Configure transfers using local symmetric memory and the MatMul mapping.
BlockComm blockCopy(resource, params);
```

### `AllocEventID`

**Source** [`comm_block_to_local_mem.hpp` L110](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L110) · `Catccos::Comm::Block`

### Description

Allocates event IDs for the copy pipeline.

### Declaration

```cpp
void AllocEventID();
```

### Parameters

No explicit parameters.

### Constraints

Call once before the first transfer. Ensure other pipelines are not using the same event IDs of this type.

### Example

```cpp
// Mark each UB slot ready for a transfer.
blockCopy.AllocEventID();
```

### `ReleaseEventID`

**Source** [`comm_block_to_local_mem.hpp` L120](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L120) · `Catccos::Comm::Block`

### Description

Releases event IDs used by this block.

### Declaration

```cpp
void ReleaseEventID();
```

### Parameters

No explicit parameters.

### Constraints

Call the matching finalizer after the last transfer to wait for all buffer slots to finish writing back.

### Example

```cpp
// Finish before other tasks on this core reuse the buffer slots.
blockCopy.ReleaseEventID();
```

### `CommBlock::operator()`

**Source** [`comm_block_to_local_mem.hpp` L132](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L132) · `Catccos::Comm::Block`

### Description

Reads the corresponding compute results from shared memory into local memory.

### Declaration

```cpp
void operator()(
    MatrixCoord const& gemmBlockShape, MatrixCoord const& outputBlockOffset, MatrixCoord const& inputBlockOffset,
    MatrixCoord const& commBlockShape, AscendC::GlobalTensor<ElementSrc> const& gmC, LayoutSrc const& layoutC,
    uint32_t const& globalLoopIdx, uint32_t const& rankIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gemmBlockShape` | `MatrixCoord const&` | Standard MatMul block shape `[rows, columns]` as two `uint32_t` values. |
| `outputBlockOffset` | `MatrixCoord const&` | `[row offset, column offset]`, two `uint32_t` values for offsets within a MatMul block. Remapping `globalLoopIdx` gives the outer output block origin. |
| `inputBlockOffset` | `MatrixCoord const&` | `[row offset, column offset]`, two `uint32_t` values. Input block origin in shared memory, in elements. |
| `commBlockShape` | `MatrixCoord const&` | Standard communication block shape `[rows, columns]` as two `uint32_t` values. Clip to the valid MatMul block at boundaries. |
| `gmC` | `AscendC::GlobalTensor<ElementSrc> const&` | Destination matrix in local GM for received results. |
| `layoutC` | `LayoutSrc const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `globalLoopIdx` | `uint32_t const&` | Zero-based flattened task index. |
| `rankIdx` | `uint32_t const&` | Source rank to read. |

### Constraints

`globalLoopIdx` must match the GEMM block mapping. All block dimensions must be positive. Offsets count elements.

### Example

```cpp
// Read this core's result block from shared memory.
blockCopy(gemmBlockShape, outputBlockOffset, inputBlockOffset, commBlockShape,
          gmC, layoutC, globalLoopIdx, rankIdx);
```

Referenced by · [Communication block template](comm_block.md)
