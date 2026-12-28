# CommBlock (Remote Chunk Copy)

[简体中文](../../../../zh/api/comm/block/comm_block_remote_chunk_copy.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Splits data at the block level for Dispatch GMM Dequant SwiGLU on Atlas A2 and Atlas A3.

**Operators** Dispatch GMM Dequant SwiGLU · **Model** MoE

**Inheritance** Partial specialization of [`CommBlock`](comm_block.md) for `AtlasCommRemoteChunkCopy`. `Params` aliases `ParamsBase<IsDynamic>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlock`](#commblock) | Locates data and scales in the same UB slot using the split point. |
| [`InitBlockLoop`](#initblockloop) | Initializes synchronization events for transfers before the block loop. |
| [`FinalizeBlockLoop`](#finalizeblockloop) | Finishes the block loop so subsequent operations can reuse core resources. |
| [`CommBlock::operator()`](#commblockoperator) | Copies one input block to two outputs. |

## Template Parameters

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class Dst0Type_, class Dst1Type_,
    class BlockShape_, class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommRemoteChunkCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, Dst0Type_, Dst1Type_, BlockShape_,
    TileRemoteCopy_, TileSwizzle_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L29)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag_` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `Dst0Type_` | `class` | Element type and matrix layout of the first output. |
| `Dst1Type_` | `class` | Element type and vector layout of the second output. |
| `BlockShape_` | `class` | Static row and column counts of the communication block. |
| `TileRemoteCopy_` | `class` | Remote read or write implementation for one tile. Determines the transfer direction. |
| `TileSwizzle_` | `class` | Tile traversal order within a block. |

## Runtime Parameters

### [`ParamsBase<false>`](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L65)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `chunkByteOffset` | `uint32_t` | Byte offset of the second field within each input row, equal to the first field's byte count. |

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L78)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `tileParams` | `TileParams` | Tile runtime parameters, including the dynamic valid shape. |
| `chunkByteOffset` | `uint32_t` | Byte offset of the second field within each input row, equal to the first field's byte count. |

## API Reference

### `CommBlock`

**Source** [`comm_block_remote_chunk_copy.hpp` L100](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L100) · `Catccos::Comm::Block`

### Description

Locates data and scales in the same UB slot using the split point.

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

`chunkByteOffset` specifies the second field's start in bytes and must match the row packing.

### Example

```cpp
// Configure separate outputs for token data and per-row scales.
RemoteCommBlock blockCopy(resource, remoteCommParams);
```

### `InitBlockLoop`

**Source** [`comm_block_remote_chunk_copy.hpp` L112](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L112) · `Catccos::Comm::Block`

### Description

Initializes synchronization events for transfers before the block loop.

### Declaration

```cpp
void InitBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

Call once before this core's block loop and pair with `FinalizeBlockLoop`.

### Example

```cpp
// Set up pipeline events before this core uses its first UB slot.
blockCopy.InitBlockLoop();
```

### `FinalizeBlockLoop`

**Source** [`comm_block_remote_chunk_copy.hpp` L122](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L122) · `Catccos::Comm::Block`

### Description

Finishes the block loop so subsequent operations can reuse core resources.

### Declaration

```cpp
void FinalizeBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

Call after `InitBlockLoop`. This only drains the local core's copy pipeline. The caller handles cross-rank synchronization.

### Example

```cpp
// After the last block, wait until this core can reuse every UB slot.
blockCopy.FinalizeBlockLoop();
```

### `CommBlock::operator()`

**Source** [`comm_block_remote_chunk_copy.hpp` L134](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L134) · `Catccos::Comm::Block`

### Description

Copies one input block to two outputs.

### Declaration

```cpp
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst0> const& gmDst0, LayoutDst0 const& layoutDst0,
    AscendC::GlobalTensor<ElementDst1> const& gmDst1, LayoutDst1 const& layoutDst1,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | Start of the selected source block. Each row holds both fields in sequence. |
| `layoutSrc` | `LayoutSrc const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `gmDst0` | `AscendC::GlobalTensor<ElementDst0> const&` | Write address for the first output matrix. |
| `layoutDst0` | `LayoutDst0 const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `gmDst1` | `AscendC::GlobalTensor<ElementDst1> const&` | Write address for the second output vector, with one element per input row. |
| `layoutDst1` | `LayoutDst1 const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `actualCommBlockShape` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `rankIdx` | `uint32_t` | Reserved for compatibility with the block interface. This implementation reads `gmSrc` directly without rank-based address translation. |

### Constraints

The source contains packed rows. The destination matrix and vector must both accommodate the valid row count.

### Example

```cpp
// Read once from the peer and split into a quantized matrix and per-token scales.
blockCopy(gmSrc, layoutSrc, gmDst0, layoutDst0, gmDst1, layoutDst1, actualCommBlockShape, rankIdx);
```

Referenced by · [Communication block template](comm_block.md)
