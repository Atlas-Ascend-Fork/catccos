# CommBlock (Local Copy)

[简体中文](../../../../zh/api/comm/block/comm_block_local_copy.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template for local copies through UB.

**Operators** AllToAllV GMM, Dispatch FFN Combine · **Model** MoE

**Inheritance** Partial specialization of [`CommBlock`](comm_block.md) for `AtlasCommLocalCopy`. `Params` aliases `ParamsBase<IsDynamic>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlock`](#commblock) | Allocates local copy slots in this core's UB based on tile size. |
| [`InitBlockLoop`](#initblockloop) | Initializes synchronization events for transfers before the block loop. |
| [`FinalizeBlockLoop`](#finalizeblockloop) | Finishes the block loop so subsequent operations can reuse core resources. |
| [`CommBlock::operator()`](#commblockoperator) | Splits and copies a local matrix block in tiles. |

## Template Parameters

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_,
    class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommLocalCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_,
    TileSwizzle_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L32)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag_` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `DstType_` | `class` | Destination tensor type specifying elements and layout. |
| `BlockShape_` | `class` | Static row and column counts of the communication block. |
| `TileRemoteCopy_` | `class` | Supplies the tile shape and runtime parameters. Data moves from local GM to UB and then back to GM. |
| `TileSwizzle_` | `class` | Tile traversal order within a block. |

## Runtime Parameters

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L72)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |
| `tileParams` | `TileParams` | Tile runtime parameters, including the dynamic valid shape. |

## API Reference

### `CommBlock`

**Source** [`comm_block_local_copy.hpp` L93](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L93) · `Catccos::Comm::Block`

### Description

Allocates local copy slots in this core's UB based on tile size.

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

Transfers data between local GM and UB. An aligned tile must fit in a single UB buffer slot.

### Example

```cpp
// Prepare UB buffers for a local matrix copy.
LocalCommBlock blockCopy(resource, params);
```

### `InitBlockLoop`

**Source** [`comm_block_local_copy.hpp` L108](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L108) · `Catccos::Comm::Block`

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

**Source** [`comm_block_local_copy.hpp` L117](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L117) · `Catccos::Comm::Block`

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

**Source** [`comm_block_local_copy.hpp` L128](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L128) · `Catccos::Comm::Block`

### Description

Splits and copies a local matrix block in tiles.

### Declaration

```cpp
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst, MatrixCoord const& actualBlockShape);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | Start of the current block in the input tensor. |
| `layoutSrc` | `LayoutSrc const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | Start of the current block in the output tensor. |
| `layoutDst` | `LayoutDst const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |

### Constraints

Initialize pipeline events first. Pass local source and destination views and clip boundary blocks to the actual dimensions.

### Example

```cpp
// Process a contiguous input block for a local expert.
blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualBlockShape);
```

## Examples and Source Code

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h)
- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README_en.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h)
- [`dispatch_gmm`](../../../../../examples/dispatch_gmm/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm/alltoallv_gmm_v2_device.h)
- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README_en.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h)
