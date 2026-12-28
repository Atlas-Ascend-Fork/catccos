# CommBlock (Hierarchical Copy)

[简体中文](../../../../zh/api/comm/block/comm_block_hierarchical_copy.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that selects tiled MTE copies or multi-queue UDMA or RDMA transfers based on the link.

**Operators** QuantMatmul AllToAll, hierarchical AllToAll · **Model** General

Both views must be row-major with the same whole-byte element type. Addresses already include the outer round offset. MTE copies tiles. Network transfers use row strides to choose contiguous or row-by-row submission. Each network request is limited to 256 MiB. After UDMA returns, wait for the relevant QPs before reusing a source slot or consuming GET results. With `Deferred` RDMA, keep the source address valid and call `QuietRdma`.

**Inheritance** Partial specialization of [`CommBlock`](comm_block.md) for `AtlasCommHierarchicalCopy`. `Params` aliases `ParamsBase<IsDynamic>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlock`](#commblock) | Allocates 32 KiB and one event ID per UB buffer slot. |
| [`CommBlock::operator()`](#commblockoperator) | Submits one block. Returns true for submitted network requests and false for MTE copies or empty blocks. |
| [`QuietRdma`](#quietrdma) | Waits for outstanding requests on every RDMA queue for a peer before reusing the send region. |

## Template Parameters

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_,
    class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommHierarchicalCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_,
    TileSwizzle_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L34)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag_` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB slots, from 1 to 8. Each occupies 32 KiB. Together they must fit in the architecture's UB. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `DstType_` | `class` | Destination tensor type specifying elements and layout. |
| `BlockShape_` | `class` | Static row and column counts of the communication block. |
| `TileRemoteCopy_` | `class` | Remote read or write implementation for one tile. Determines the transfer direction. |
| `TileSwizzle_` | `class` | Tile traversal order within a block. |

## Runtime Parameters

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L87)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |

## API Reference

### `CommBlock`

**Source** [`comm_block_hierarchical_copy.hpp` L103](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L103) · `Catccos::Comm::Block`

### Description

Allocates 32 KiB and one event ID per UB buffer slot.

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

Use identical element types and row-major layouts. Allocate 1 to 8 UB slots of 32 KiB each within this core's UB capacity.

### Example

```cpp
// Configure hierarchical transfers on this core for QuantMatmul AllToAll.
BlockComm blockCopy(resource, params);
```

### `CommBlock::operator()`

**Source** [`comm_block_hierarchical_copy.hpp` L120](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L120) · `Catccos::Comm::Block`

### Description

Submits one block. Returns true for submitted network requests and false for MTE copies or empty blocks.

### Declaration

```cpp
bool operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx, CopyTransport transport, uint32_t qpNum = 1,
    RdmaCompletion rdmaCompletion = RdmaCompletion::Wait);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | Start of the current block in the input tensor. |
| `layoutSrc` | `LayoutSrc const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | Start of the current block in the output tensor. |
| `layoutDst` | `LayoutDst const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `actualCommBlockShape` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `rankIdx` | `uint32_t` | Peer rank for this transfer. |
| `transport` | `CopyTransport` | Transport to this peer. Use `Mte`, `Udma`, or `Rdma`. |
| `qpNum` | `uint32_t = 1` | Number of queue pairs, from 1 to 4, limited to the number allocated for this peer. |
| `rdmaCompletion` | `RdmaCompletion = RdmaCompletion::Wait` | `Wait` waits during this copy. With `Deferred`, the caller invokes `QuietRdma` later. |

### Constraints

For network transfers, `qpNum` must be 1 to 4 and within the configured count. Wait for UDMA and deferred RDMA requests before reusing buffers or consuming Get results.

### Example

```cpp
// Wait for RDMA by default. Both addresses include the current window offset.
bool submitted = blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape,
                           rankIdx, Catccos::detail::CopyTransport::Rdma, qpNum);
```

### `QuietRdma`

**Source** [`comm_block_hierarchical_copy.hpp` L156](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L156) · `Catccos::Comm::Block`

### Description

Waits for outstanding requests on every RDMA queue for a peer before reusing the send region.

### Declaration

```cpp
void QuietRdma(uint32_t rankIdx, uint32_t qpNum = 1);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rankIdx` | `uint32_t` | Peer rank for this transfer. |
| `qpNum` | `uint32_t = 1` | Number of queue pairs, from 1 to 4, limited to the number allocated for this peer. |

### Constraints

Available only in RDMA builds. Cover all QPs used for this peer in this batch. Preserve source data until the wait completes.

### Example

```cpp
// With Deferred, wait for this peer's RDMA requests before overwriting the send region.
blockCopy.QuietRdma(rankIdx, qpNum);
```

## Examples and Source Code

- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README_en.md) · [`ascend950_quant_matmul_alltoall_device.h`](../../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h)
