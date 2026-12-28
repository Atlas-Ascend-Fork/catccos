# TileRemoteCopy

[简体中文](../../../../zh/api/comm/tile/tile_remote_copy.md)

> [Source](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Specify source and destination layouts, valid extents, and the peer rank.

**Operators** AllGather MatMul, cross-rank tile copies · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`TileRemoteCopy`](#tileremotecopy) | Selects a cross-rank copy implementation for one tile by direction and transport. |
| [`TileRemoteCopy · Get / Mte`](#tileremotecopy-get-mte) | Reads from a peer into local memory through UB using row and column extents. |
| [`TileRemoteCopy · Put / Mte`](#tileremotecopy-put-mte) | Writes from local memory to a peer through UB using row and column extents. |
| [`TileRemoteCopy · Get / Rdma`](#tileremotecopy-get-rdma) | Reads from a peer over RoCE and waits for QP 0. |
| [`TileRemoteCopy · Put / Rdma`](#tileremotecopy-put-rdma) | Writes to a peer over RoCE and waits for QP 0. |
| [`TileRemoteCopy · Get / Udma`](#tileremotecopy-get-udma) | Submits an asynchronous UDMA read from a peer. The caller waits for completion. |
| [`TileRemoteCopy · Put / Udma`](#tileremotecopy-put-udma) | Submits an asynchronous UDMA write to a peer. The caller waits for completion. |

### TileRemoteCopy · 4 member functions

| API | Description |
| --- | --- |
| [`ParamsBase<false>`](#tileremotecopy-paramsbase-false) | Converts the compile-time tile shape to row and column coordinates. |
| [`ParamsBase<false>::TileShape()`](#tileremotecopy-paramsbase-false-tileshape) | Gets the tile dimensions set in the template. |
| [`ParamsBase<true>`](#tileremotecopy-paramsbase-true) | Stores a 2D tile shape supplied at runtime. |
| [`ParamsBase<true>::TileShape()`](#tileremotecopy-paramsbase-true-tileshape) | Gets the tile dimensions set at runtime. |

## `TileRemoteCopy`

**Source** [`tile_remote_copy.hpp` L29](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29) · [L49](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L49) · struct template · `Catccos::Comm::Tile`

### Description

Selects a cross-rank copy implementation for one tile by direction and transport.

**Inheritance** Class template with no explicit base class. Combine `Get` or `Put` with `Mte`, `Rdma`, or `Udma` to select one of six partial specializations. In each, `Params` aliases `ParamsBase<IsDynamic>`.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_,
    detail::CopyDirect CopyDirect_,
    detail::CopyTransport CopyTransport_>
struct TileRemoteCopy;
```

### Parameters

### Input Select source and destination types, tile shape, Get or Put, and transport. Pass tensors, layouts, valid shape, and peer rank when calling

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `ArchTag` | `class` | Architecture tag for the target processor. |
| `IsDynamic_` | `bool` | Selects static or dynamic `Params`. The `copyShape` and layouts passed to `operator()` determine the actual transfer size. |
| `SrcType_` | `class` | Source tensor type providing `Element` and `Layout`. |
| `DstType_` | `class` | Destination tensor type providing `Element` and `Layout`. Both layout parameters are currently declared as `LayoutDst const&`. |
| `TileShape_` | `class` | Static tile shape type. `ToCoord()` returns `[tile rows, tile columns]` as two `uint32_t` values. |
| `CopyDirect_` | `detail::CopyDirect` | `Get` reads from a peer. `Put` writes to a peer. |
| `CopyTransport_` | `detail::CopyTransport` | `Mte` handles 2D tiles. `Rdma` and `Udma` transfer contiguous data based on the source row stride. |

### Output A callable copy object. `operator()` returns `void` and writes to the local or peer destination buffer

### Constraints

Default-construct one of the six partial specializations. Both layouts must be compatible with `LayoutDst` in the signature.

### Example

**AllGather MatMul** · Selecting a tile implementation at compile time to write A to a peer

In AllGather, each rank sends its own slice of A to the other ranks. `CommBlock` calls the object configured below as it traverses tiles.

```cpp
// Source and destination both hold A. Use void for the static shape because tile size is set at runtime.
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    Catccos::detail::CopyDirect::Put,     // Write to the peer.
    Catccos::detail::CopyTransport::Mte>; // Use MTE to transfer through UB.
```

**Source locations** [Copy implementation selection L74](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L74) · [Communication block call L153](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L153)

**Related APIs** [`TileRemoteCopy · Get / Mte`](#tileremotecopy-get-mte), [`TileRemoteCopy · Put / Mte`](#tileremotecopy-put-mte), [`TileRemoteCopy · Get / Rdma`](#tileremotecopy-get-rdma), [`TileRemoteCopy · Put / Rdma`](#tileremotecopy-put-rdma), [`TileRemoteCopy · Get / Udma`](#tileremotecopy-get-udma), [`TileRemoteCopy · Put / Udma`](#tileremotecopy-put-udma), [`CopyDirect`](../../../../../include/catccos/detail/remote_copy_type.hpp#L17), [`CopyTransport`](../../../../../include/catccos/detail/remote_copy_type.hpp#L18)

[Back to Index](#api-index)

## TileRemoteCopy ParamsBase false

**Source** [`tile_remote_copy.hpp` L54](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L54) · [L57](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L57) · parameter struct · `Catccos::Comm::Tile::TileRemoteCopy`

### Description

Converts the compile-time tile shape to row and column coordinates.

**Inheritance** Explicit specialization of the nested `ParamsBase` template. No explicit base class.

### Declaration

```cpp
template <>
struct ParamsBase<false> {
    // Default construction.
    ParamsBase();
};
```

### Parameters

### Input No runtime parameters. Uses `TileShape_`

### Output With `IsDynamic_ = false`, `Params` aliases `ParamsBase<false>`. `TileShape()` returns a 2D `MatrixCoord` with two `uint32_t` components, `[tile rows, tile columns]`

### Constraints

In static mode, `TileShape_` must provide `ToCoord()`. Passing `void` is invalid.

This example uses `Get / Mte`. Each of the other five partial specializations defines its own equivalent `Params`.

### Example

```cpp
// TileCopy is a copy specialization with a fixed tile shape.
TileCopy::Params params{};
```

[Back to Index](#api-index)

## TileRemoteCopy ParamsBase false TileShape

**Source** [`tile_remote_copy.hpp` L60](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L60) · `Catccos::Comm::Tile::TileRemoteCopy`

### Description

Gets the tile dimensions set in the template.

### Declaration

```cpp
static MatrixCoord TileShape();
```

### Parameters

### Input No explicit parameters. Constructs the shape with `TileShape_::ToCoord()`

### Output A `MatrixCoord` with two `uint32_t` values, `[tile rows, tile columns]`, specifying the configured tile size. `copyShape` and layouts determine actual transfer extents

### Constraints

For static tiles only. Returns the full tile shape. Pass partial tile sizes separately at the call site.

### Example

```cpp
// Schedule transfers based on the compile-time full tile shape.
auto tile = TileCopy::Params::TileShape();
```

**Related APIs** [`ParamsBase<false>`](#tileremotecopy-paramsbase-false)

[Back to Index](#api-index)

## TileRemoteCopy ParamsBase true

**Source** [`tile_remote_copy.hpp` L63](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L63) · [L68](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L68) · [L71](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L71) · parameter struct · `Catccos::Comm::Tile::TileRemoteCopy`

### Description

Stores a 2D tile shape supplied at runtime.

**Inheritance** Explicit specialization of the nested `ParamsBase` template. No explicit base class.

### Declaration

```cpp
template <>
struct ParamsBase<true> {
    // Set tileShape after default construction.
    ParamsBase();
    // Store the supplied shape.
    ParamsBase(MatrixCoord tileShape_);
};
```

### Parameters

### Input Rows and columns of a 2D tile

| Name | Type | Description and Values |
| --- | --- | --- |
| `tileShape_` | `MatrixCoord` | `[tile rows, tile columns]`, two `uint32_t` values specifying the tile size per transfer. `copyShape` gives the actual extent of a partial tile. |

### Output With `IsDynamic_ = true`, `Params` aliases `ParamsBase<true>`. `TileShape()` returns a 2D `MatrixCoord` with two `uint32_t` components, `[tile rows, tile columns]`

### Constraints

In dynamic mode, set valid rows and columns before calling `TileShape()`.

This example uses `Get / Mte`. Each of the other five partial specializations defines its own equivalent `Params`.

### Example

```cpp
// Set each tile to 16 rows and 128 columns at runtime.
TileCopy::Params params{Catlass::MatrixCoord{16, 128}};
```

[Back to Index](#api-index)

## TileRemoteCopy ParamsBase true TileShape

**Source** [`tile_remote_copy.hpp` L74](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L74) · `Catccos::Comm::Tile::TileRemoteCopy`

### Description

Gets the tile dimensions set at runtime.

### Declaration

```cpp
MatrixCoord TileShape() const;
```

### Parameters

### Input No explicit parameters. Reads this object's `tileShape`

### Output A `MatrixCoord` with two `uint32_t` values, `[tile rows, tile columns]`, specifying the configured tile size. `copyShape` and layouts determine actual transfer extents

### Constraints

Only dynamic configurations read the shape from the object. Both dimensions must be positive.

### Example

```cpp
// Pass the current transfer's tile size to the tile scheduler.
auto tile = params.TileShape();
```

**Related APIs** [`ParamsBase<true>`](#tileremotecopy-paramsbase-true)

[Back to Index](#api-index)

## TileRemoteCopy Get Mte

**Source** [`tile_remote_copy.hpp` L37](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L37) · [L82](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L82) · specialization · operator() · `Catccos::Comm::Tile`

### Description

Reads from a peer into local memory through UB using row and column extents.

**Inheritance** Partial specialization of `TileRemoteCopy`. No explicit base class. See the [primary template](#api-index) for common type parameters.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Get, detail::CopyTransport::Mte> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### Parameters

### Input Source and destination tensors, transfer extents, workspace, and peer rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | Output | Local destination view in GM. |
| `dstLayout` | `LayoutDst const&` | Input | Destination layout. The row stride gives the distance between row starts in elements. |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | Input | Use the local symmetric address and `peerIdx` to locate the peer's source data. |
| `srcLayout` | `LayoutDst const&` | Input | Source layout. `stride(0)` counts elements per row stride. The signature declares this parameter as `LayoutDst const&`. |
| `copyShape` | `MatrixCoord const&` | Input | `[valid rows, valid columns per row]`, two `uint32_t` values. Each row copies only valid columns. Their count must fit both row strides. |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | Workspace | Local UB large enough for the current tile. Include per-row padding to C0 alignment for the standard path. |
| `copyEventId` | `uint32_t` | Input | Hardware event ID for the handoff from MTE2 to MTE3. |
| `peerIdx` | `uint32_t` | Input | Global rank ID of the peer to read from. |

### Output `void`. Writes through UB to the local destination matrix. The `MTE2_MTE3` event only orders this read and write. Confirm writeback before reusing UB

### Constraints

Map the peer source address through symmetric SHMEM. Reuse the UB slot only after writeback.

`aclshmem_ptr` maps the source view to the peer. The standard path copies the rows and columns in `copyShape` and allows different source and destination row strides. `AscendC::int4b_t` sources use a dedicated row-major copy.

### Example

```cpp
// Read the slice needed for local computation from the peer.
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
```

**Related APIs** [`TileRemoteCopy`](#tileremotecopy-1), [`TileRemoteCopy · Put / Mte`](#tileremotecopy-put-mte)

[Back to Index](#api-index)

## TileRemoteCopy Put Mte

**Source** [`tile_remote_copy.hpp` L140](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L140) · [L185](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L185) · specialization · operator() · `Catccos::Comm::Tile`

### Description

Writes from local memory to a peer through UB using row and column extents.

**Inheritance** Partial specialization of `TileRemoteCopy`. No explicit base class. See the [primary template](#api-index) for common type parameters.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Put, detail::CopyTransport::Mte> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### Parameters

### Input Source and destination tensors, transfer extents, workspace, and peer rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | Output | Symmetric GM view locating the peer's destination. The peer receives at the same offset. |
| `dstLayout` | `LayoutDst const&` | Input | Destination layout. The row stride gives the distance between row starts in elements. |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | Input | Local source GM view to send. |
| `srcLayout` | `LayoutDst const&` | Input | Source layout. `stride(0)` counts elements per row stride. The signature declares this parameter as `LayoutDst const&`. |
| `copyShape` | `MatrixCoord const&` | Input | `[valid rows, valid columns per row]`, two `uint32_t` values. Each row copies only valid columns. Their count must fit both row strides. |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | Workspace | Local UB large enough for the current tile. Include per-row padding to C0 alignment for the standard path. |
| `copyEventId` | `uint32_t` | Input | Hardware event ID for the handoff from MTE2 to MTE3. |
| `peerIdx` | `uint32_t` | Input | Global rank ID of the peer to write to. |

### Output `void`. Writes through UB to the peer destination matrix. The `MTE2_MTE3` event only orders this read and write. Confirm writeback before reusing UB

### Constraints

Map the peer destination address through symmetric SHMEM. Reuse the UB slot only after writeback.

`aclshmem_ptr` maps the destination view to the peer. The standard path copies the rows and columns in `copyShape` and allows different source and destination row strides.

### Example

**AllGather MatMul** · Writing a tile of A to a peer receive slot on AIV

The communication block slices the source and destination views before reusing the current UB slot. Pass the destination view first and the source view second in the tile interface. The final argument specifies the peer rank.

```cpp
// Wait for the previous MTE3 writeback before MTE2 overwrites this UB slot.
auto eventId = copyEventIdList[ubListId];
AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);

// actualTileShape is [valid rows, valid columns per row]. Copy only remaining rows and columns in the last tile.
tileRemoteCopy(gmTileDst, layoutTileDst, gmTileSrc, layoutTileSrc,
               actualTileShape, ubSList[ubListId], eventId, rankIdx);

// Record the writeback completion event for the next reuse of this slot.
AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
```

**Source locations** [Communication block loop L152](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L152) · [Operator configuration L75](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L75)

**Related APIs** [`TileRemoteCopy`](#tileremotecopy), [`TileRemoteCopy · Get / Mte`](#tileremotecopy-get-mte)

[Back to Index](#api-index)

## TileRemoteCopy Get Rdma

**Source** [`tile_remote_copy.hpp` L224](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L224) · [L269](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L269) · specialization · operator() · `Catccos::Comm::Tile`

### Description

Reads from a peer over RoCE and waits for QP 0.

**Inheritance** Partial specialization of `TileRemoteCopy`. No explicit base class. See the [primary template](#api-index) for common type parameters.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Get, detail::CopyTransport::Rdma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### Parameters

### Input Source and destination tensors, transfer extents, workspace, and peer rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | Output | Local destination view in GM. |
| `dstLayout` | `LayoutDst const&` | Reserved | Unused by this implementation. The destination must hold the full contiguous transfer. |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | Input | Use the local symmetric address and `peerIdx` to locate the peer's source data. |
| `srcLayout` | `LayoutDst const&` | Input | Source layout. `stride(0)` counts elements per row stride. The signature declares this parameter as `LayoutDst const&`. |
| `copyShape` | `MatrixCoord const&` | Input | `[valid rows, valid columns per row]`, two `uint32_t` values. The contiguous element count is valid rows × source row stride. The second dimension does not affect length. Row padding is included. |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | Reserved | Unused. SHMEM reserves 128 bytes of UB internally. |
| `copyEventId` | `uint32_t` | Reserved | Unused by the current RoCE implementation. |
| `peerIdx` | `uint32_t` | Input | Global rank ID of the peer to read from. |

### Output `void`. Reads peer data into local `dstTensor`. After submission, `aclshmemx_roce_quiet` waits for this peer's QP 0

### Constraints

Both regions must hold all elements covered by the source stride contiguously. The call waits for peer QP 0 before returning.

`aclshmemx_roce_get_nbi` transfers `copyShape.row() × srcLayout.stride(0) × source element bits ÷ 8` bytes. For `copyShape = [2, 5]`, a source stride of 8 elements, and 2 bytes per element, the transfer includes padding and totals `2 × 8 × 2 = 32` bytes.

### Example

```cpp
// Read the slice needed for local computation from the peer.
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Rdma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
```

**Related APIs** [`TileRemoteCopy`](#tileremotecopy-1), [`TileRemoteCopy · Put / Rdma`](#tileremotecopy-put-rdma)

[Back to Index](#api-index)

## TileRemoteCopy Put Rdma

**Source** [`tile_remote_copy.hpp` L289](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L289) · [L334](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L334) · specialization · operator() · `Catccos::Comm::Tile`

### Description

Writes to a peer over RoCE and waits for QP 0.

**Inheritance** Partial specialization of `TileRemoteCopy`. No explicit base class. See the [primary template](#api-index) for common type parameters.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Put, detail::CopyTransport::Rdma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### Parameters

### Input Source and destination tensors, transfer extents, workspace, and peer rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | Output | Symmetric GM view locating the peer's destination. The peer receives at the same offset. |
| `dstLayout` | `LayoutDst const&` | Reserved | Unused by this implementation. The destination must hold the full contiguous transfer. |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | Input | Local source GM view to send. |
| `srcLayout` | `LayoutDst const&` | Input | Source layout. `stride(0)` counts elements per row stride. The signature declares this parameter as `LayoutDst const&`. |
| `copyShape` | `MatrixCoord const&` | Input | `[valid rows, valid columns per row]`, two `uint32_t` values. The contiguous element count is valid rows × source row stride. The second dimension does not affect length. Row padding is included. |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | Reserved | Unused. SHMEM reserves 128 bytes of UB internally. |
| `copyEventId` | `uint32_t` | Reserved | Unused by the current RoCE implementation. |
| `peerIdx` | `uint32_t` | Input | Global rank ID of the peer to write to. |

### Output `void`. Writes local `srcTensor` to the peer destination. After submission, `aclshmemx_roce_quiet` waits for this peer's QP 0

### Constraints

Both regions must hold all elements covered by the source stride contiguously. The call waits for peer QP 0 before returning.

`aclshmemx_roce_put_nbi` transfers `copyShape.row() × srcLayout.stride(0) × source element bits ÷ 8` bytes. For `copyShape = [2, 5]`, a source stride of 8 elements, and 2 bytes per element, the transfer includes padding and totals `2 × 8 × 2 = 32` bytes.

### Example

```cpp
// Write the prepared local slice to the peer.
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Rdma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
```

**Related APIs** [`TileRemoteCopy`](#tileremotecopy), [`TileRemoteCopy · Get / Rdma`](#tileremotecopy-get-rdma)

[Back to Index](#api-index)

## TileRemoteCopy Get Udma

**Source** [`tile_remote_copy.hpp` L354](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L354) · [L400](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L400) · specialization · operator() · `Catccos::Comm::Tile`

### Description

Submits an asynchronous UDMA read from a peer. The caller waits for completion.

**Inheritance** Partial specialization of `TileRemoteCopy`. No explicit base class. See the [primary template](#api-index) for common type parameters.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Get, detail::CopyTransport::Udma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### Parameters

### Input Source and destination tensors, transfer extents, workspace, and peer rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | Output | Local destination view in GM. |
| `dstLayout` | `LayoutDst const&` | Reserved | Unused by this implementation. The destination must hold the full contiguous transfer. |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | Input | Use the local symmetric address and `peerIdx` to locate the peer's source data. |
| `srcLayout` | `LayoutDst const&` | Input | Source layout. `stride(0)` counts elements per row stride. The signature declares this parameter as `LayoutDst const&`. |
| `copyShape` | `MatrixCoord const&` | Input | `[valid rows, valid columns per row]`, two `uint32_t` values. The contiguous element count is valid rows × source row stride. The second dimension does not affect length. Row padding is included. |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | Workspace | Provide at least 256 bytes of aligned, exclusive WQE workspace with no outstanding accesses. |
| `copyEventId` | `uint32_t` | Input | Event ID for the nonblocking UDMA interface. Must be available before the call. |
| `peerIdx` | `uint32_t` | Input | Global rank ID of the peer to read from. |

### Output `void`. Reads peer data into local `dstTensor`. The call only submits the request. Execute `quiet` for that peer before consuming results, reusing the send region, or posting a completion marker

### Constraints

`tmpUb` must provide 256 bytes of exclusive, aligned WQE space. Wait for peer UDMA completion before using Get results or reusing the Put source.

`aclshmemx_udma_get_nbi` transfers `copyShape.row() × srcLayout.stride(0) × source element bits ÷ 8` bytes. For `copyShape = [2, 5]`, a source stride of 8 elements, and 2 bytes per element, the transfer includes padding and totals `2 × 8 × 2 = 32` bytes.

### Example

```cpp
// Read the slice needed for local computation from the peer.
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Udma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
aclshmemx_udma_quiet(peerIdx);
```

**Related APIs** [`TileRemoteCopy`](#tileremotecopy-1), [`TileRemoteCopy · Put / Udma`](#tileremotecopy-put-udma)

[Back to Index](#api-index)

## TileRemoteCopy Put Udma

**Source** [`tile_remote_copy.hpp` L422](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L422) · [L468](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L468) · specialization · operator() · `Catccos::Comm::Tile`

### Description

Submits an asynchronous UDMA write to a peer. The caller waits for completion.

**Inheritance** Partial specialization of `TileRemoteCopy`. No explicit base class. See the [primary template](#api-index) for common type parameters.

### Declaration

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Put, detail::CopyTransport::Udma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### Parameters

### Input Source and destination tensors, transfer extents, workspace, and peer rank

| Parameter | Type | Direction | Description |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | Output | Symmetric GM view locating the peer's destination. The peer receives at the same offset. |
| `dstLayout` | `LayoutDst const&` | Reserved | Unused by this implementation. The destination must hold the full contiguous transfer. |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | Input | Local source GM view to send. |
| `srcLayout` | `LayoutDst const&` | Input | Source layout. `stride(0)` counts elements per row stride. The signature declares this parameter as `LayoutDst const&`. |
| `copyShape` | `MatrixCoord const&` | Input | `[valid rows, valid columns per row]`, two `uint32_t` values. The contiguous element count is valid rows × source row stride. The second dimension does not affect length. Row padding is included. |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | Workspace | Provide at least 256 bytes of aligned, exclusive WQE workspace with no outstanding accesses. |
| `copyEventId` | `uint32_t` | Input | Event ID for the nonblocking UDMA interface. Must be available before the call. |
| `peerIdx` | `uint32_t` | Input | Global rank ID of the peer to write to. |

### Output `void`. Writes local `srcTensor` to the peer destination. The call only submits the request. Execute `quiet` for that peer before consuming results, reusing the send region, or posting a completion marker

### Constraints

`tmpUb` must provide 256 bytes of exclusive, aligned WQE space. Wait for peer UDMA completion before using Get results or reusing the Put source.

`aclshmemx_udma_put_nbi` transfers `copyShape.row() × srcLayout.stride(0) × source element bits ÷ 8` bytes. For `copyShape = [2, 5]`, a source stride of 8 elements, and 2 bytes per element, the transfer includes padding and totals `2 × 8 × 2 = 32` bytes.

### Example

```cpp
// Write the prepared local slice to the peer.
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Udma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
aclshmemx_udma_quiet(peerIdx);
```

**Related APIs** [`TileRemoteCopy`](#tileremotecopy), [`TileRemoteCopy · Get / Udma`](#tileremotecopy-get-udma)

[Back to Index](#api-index)

## Examples and Source Code

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

See the [operator list](../../../operators.md) for more examples.

Direct dependencies · [Row-major INT4 copy](copy_int4_rowmajor.md)
