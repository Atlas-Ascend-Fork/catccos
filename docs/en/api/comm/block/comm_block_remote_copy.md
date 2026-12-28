# CommBlock (Remote Copy)

[简体中文](../../../../zh/api/comm/block/comm_block_remote_copy.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that schedules tile transfers between local and peer ranks.

**Operators** AllGather MatMul, Quant AllGather · **Model** General

The 2D MTE specialization tiles the data by layout. The 1D specialization uses MTE Get to read contiguous elements from a peer. Call `InitBlockLoop()` before the loop and `FinalizeBlockLoop()` afterward for both.

The [UDMA specialization](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L307) uses a 2D interface. The supplied tile submits network requests. This specialization has no loop methods. Wait for completion before reusing GM data or reading results.

**Inheritance** Three partial specializations of `CommBlock` handle 2D MTE, 1D MTE, and UDMA. For 2D MTE, `Params` aliases `ParamsBase<IsDynamic>`. The 1D MTE version defines its own `Params`. UDMA construction needs only core resources. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlock`](#commblock) | Allocates UB data buffers or queue submission space for the selected transport. |
| [`InitBlockLoop`](#initblockloop) | Initializes synchronization events for transfers before the block loop. |
| [`FinalizeBlockLoop`](#finalizeblockloop) | Finishes the block loop so subsequent operations can reuse core resources. |
| [`CommBlock::operator()`](#commblockoperator) | Transfers valid data between the local and specified ranks using the selected transport. |

## Template Parameters

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_,
    class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_,
    TileSwizzle_>;

template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_>

class CommBlock<AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_>;

template <class ArchTag_, uint32_t UB_STAGES_, class SrcType_, class DstType_, class TileRemoteCopy_>
class CommBlock<AtlasCommUdmaRemoteCopy<ArchTag_, UB_STAGES_>, SrcType_, DstType_, TileRemoteCopy_>;
```

### [`CommBlock · AtlasCommRemoteCopy` (2D)](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L35)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag_` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `DstType_` | `class` | Destination tensor type specifying elements and layout. |
| `BlockShape_` | `class` | Static row and column counts of the communication block. |
| `TileRemoteCopy_` | `class` | Remote read or write implementation for one tile. Determines the transfer direction. |
| `TileSwizzle_` | `class` | Tile traversal order within a block. |

### [`CommBlock · AtlasCommRemoteCopy` (1D)](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L171)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag_` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `DstType_` | `class` | Destination tensor type specifying elements and layout. |
| `BlockShape_` | `class` | Static row and column counts of the communication block. |

### [`CommBlock · AtlasCommUdmaRemoteCopy`](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L270)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag_` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `DstType_` | `class` | Destination tensor type specifying elements and layout. |
| `TileRemoteCopy_` | `class` | Remote read or write implementation for one tile. Determines the transfer direction. |

## Runtime Parameters

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L73)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `tileParams` | `TileParams` | Tile runtime parameters, including the dynamic valid shape. |

### [`Params`](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L192)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShape` | `uint32_t` | Reserved in the 1D specialization. `actualCommBlockShape` in `operator()` supplies the actual element count. |

## API Reference

### `CommBlock`

**Source** [`comm_block_remote_copy.hpp` L94](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L94) · [L201](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L201) · [L290](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L290) · `Catccos::Comm::Block`

### Description

Allocates UB data buffers or queue submission space for the selected transport.

### Declaration

```cpp
// 2D MTE
CommBlock(Catlass::Arch::Resource<ArchTag>& resource, Params const& params);

// 1D MTE
CommBlock(Catlass::Arch::Resource<ArchTag>& resource, Params const&);

// UDMA
CommBlock(Catlass::Arch::Resource<ArchTag>& resource);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `params` | `Params const&` | Configuration for this specialization. See Runtime Parameters for the fields. |
| *(unused)* | `Params const&` | Reserved overload parameter. The function body does not reference it by name. |

### Constraints

Pass the respective `Params` for 2D and 1D MTE. UDMA takes only `resource` and uses UB for request submission.

### Example

```cpp
// Construct MTE or UDMA according to the selected transport.
BlockComm blockCopy(resource, params);
UdmaBlockComm udmaCopy(resource);
```

### `InitBlockLoop`

**Source** [`comm_block_remote_copy.hpp` L104](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L104) · [1D MTE L212](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L212) · `Catccos::Comm::Block`

### Description

Initializes synchronization events for transfers before the block loop.

### Declaration

```cpp
void InitBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

For MTE only. Initialize all stage events before the first transfer.

### Example

```cpp
// Set up pipeline events before this core uses its first UB slot.
blockCopy.InitBlockLoop();
```

### `FinalizeBlockLoop`

**Source** [`comm_block_remote_copy.hpp` L114](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L114) · [1D MTE L222](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L222) · `Catccos::Comm::Block`

### Description

Finishes the block loop so subsequent operations can reuse core resources.

### Declaration

```cpp
void FinalizeBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

For MTE only. Pair with `InitBlockLoop`. The caller waits for UDMA completion separately.

### Example

```cpp
// After the last block, wait until this core can reuse every UB slot.
blockCopy.FinalizeBlockLoop();
```

### `CommBlock::operator()`

**Source** [`comm_block_remote_copy.hpp` L126](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L126) · [L231](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L231) · [UDMA L307](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L307) · `Catccos::Comm::Block`

### Description

Transfers valid data between the local and specified ranks using the selected transport.

### Declaration

```cpp
// 2D MTE and UDMA
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);

// 1D MTE
void operator()(
    AscendC::GlobalTensor<ElementSrc>& gmSrc, AscendC::GlobalTensor<ElementDst>& gmDst,
    uint32_t const& actualCommBlockShape, uint32_t rankIdx);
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
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc>&` | Start of the current block in the input tensor. |
| `gmDst` | `AscendC::GlobalTensor<ElementDst>&` | Start of the current block in the output tensor. |
| `actualCommBlockShape` | `uint32_t const&` | Number of contiguous 1D elements to transfer. |

### Constraints

1D MTE copies contiguous elements. 2D MTE schedules blocks by tile. UDMA only submits requests. Wait for completion before reusing GM.

### Example

```cpp
// In AllGather, write the local slice of A to the specified peer.
blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape, rankIdx);
```

## Examples and Source Code

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h)
- [`ascend950_mx_quant_allgather`](../../../../../examples/ascend950_mx_quant_allgather/README_en.md) · [`mx_quant_allgather_device.h`](../../../../../examples/ascend950_mx_quant_allgather/mx_quant_allgather_device.h)
- [`ascend950_quant_allgather`](../../../../../examples/ascend950_quant_allgather/README_en.md) · [`quant_allgather_device.h`](../../../../../examples/ascend950_quant_allgather/quant_allgather_device.h)
- [`ascend950_quant_alltoall`](../../../../../examples/ascend950_quant_alltoall/README_en.md) · [`quant_alltoall_device.h`](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h)
