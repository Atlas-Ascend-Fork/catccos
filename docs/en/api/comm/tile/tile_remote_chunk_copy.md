# TileRemoteChunkCopy

[简体中文](../../../../zh/api/comm/tile/tile_remote_chunk_copy.md)

> [Source](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`tile_remote_chunk_copy.hpp` L23](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L23) · [L31](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L31) · `Catccos::Comm::Tile`

## Description

Copies tiles to two outputs for Dispatch GMM Dequant SwiGLU on Atlas A2 and Atlas A3.

**Operators** Dispatch GMM Dequant SwiGLU · **Model** MoE

This specialization combines one GM-to-UB read with two UB-to-GM writes. The [dual-output copy block](../block/comm_block_remote_chunk_copy.md) schedules the transfers.

**Inheritance** `TileRemoteChunkCopy` selects a partial specialization by direction and transport. `Params` aliases `ParamsBase<IsDynamic>`. `CopyGmToUbC`, `CopyUbToGmD0`, and `CopyUbToGmD1` alias the three copy types. No explicit base class.

## Signature

```cpp
template <
    class ArchTag, bool IsDynamic_, class SrcType_, class Dst0Type_, class Dst1UbType_, class Dst1Type_,
    class TileShape_, detail::CopyDirect CopyDirect_, detail::CopyTransport CopyTransport_>
struct TileRemoteChunkCopy;

template <
    class ArchTag, bool IsDynamic_, class SrcType_, class Dst0Type_, class Dst1UbType_, class Dst1Type_,
    class TileShape_>
struct TileRemoteChunkCopy<
    ArchTag, IsDynamic_, SrcType_, Dst0Type_, Dst1UbType_, Dst1Type_, TileShape_, detail::CopyDirect::Get,
    detail::CopyTransport::Mte>;
```

## Parameters

### Template Parameters

[`TileRemoteChunkCopy`](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L23)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `IsDynamic_` | `bool` | `true` reads shapes from runtime parameters. `false` uses compile-time shapes. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `Dst0Type_` | `class` | Element type and matrix layout of the first output. |
| `Dst1UbType_` | `class` | Element type and layout of the second output in UB before writeback. |
| `Dst1Type_` | `class` | Element type and vector layout of the second output. |
| `TileShape_` | `class` | Static shape of one tile transfer. |
| `CopyDirect_` | `detail::CopyDirect` | This specialization uses `CopyDirect::Get`. Supply the source block at its resolved address. |
| `CopyTransport_` | `detail::CopyTransport` | This specialization uses `CopyTransport::Mte`. |

### Runtime Parameters

`Params::TileShape()` returns the rows and columns per tile. Static configuration uses `TileShape_::ToCoord()`. Dynamic configuration reads the `tileShape` field below.

#### [`ParamsBase<true>`](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L68)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `tileShape` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Logical full-block shape. Clip to the remaining elements at boundaries. |

## Constraints

Use `Get` with `Mte`. The second output is row-major in UB and a vector in GM. This type supplies copy components. The communication block runs the block loop.

## Example

```cpp
// Dispatch GMM Dequant SwiGLU fetches quantized data and per-token scales together.
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteChunkCopy<
    ArchTag, true, RemoteSrcType, RemoteDstType, RemotePerTokenScaleUbType,
    RemotePerTokenScaleType, void, Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
TileRemoteCopy::Params tileParams{commTileShape};
```

## Examples and Source Code

- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README_en.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)

Direct dependencies · [Writeback from UB to GM](copy_ub_to_gm.md)
