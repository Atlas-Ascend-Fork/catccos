# CommBlock (RDMA Copy)

[简体中文](../../../../zh/api/comm/block/comm_block_rdma_copy.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_rdma_copy.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`comm_block_rdma_copy.hpp` L54](../../../../../include/catccos/comm/block/comm_block_rdma_copy.hpp#L54) · `Catccos::Comm::Block`

## Description

Uses an RDMA tile to copy one contiguous block. Returns immediately for zero rows. The provided RDMA specialization of `TileRemoteCopy` waits for peer QP 0 after submission.

**Operators** RDMA AllGather MatMul · **Model** General

**Inheritance** Partial specialization of [`CommBlock`](comm_block.md) for `AtlasA2CommRdmaCopy`. No explicit base class.

## Signature

```cpp
template <uint32_t UB_STAGES_, class SrcType_, class DstType_, class TileRemoteCopy_>
class CommBlock<AtlasA2CommRdmaCopy<UB_STAGES_>, SrcType_, DstType_, TileRemoteCopy_> {
public:
    void operator()(
        AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
        AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
        MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);
};
```

## Parameters

### Template Parameters

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_rdma_copy.hpp#L33)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `SrcType_` | `class` | Source tensor type specifying elements and layout. |
| `DstType_` | `class` | Destination tensor type specifying elements and layout. |
| `TileRemoteCopy_` | `class` | Remote read or write implementation for one tile. Determines the transfer direction. |

### Copy Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | Start of the current block in the input tensor. |
| `layoutSrc` | `LayoutSrc const&` | Source matrix layout. RDMA uses the source row stride to compute the contiguous transfer length. |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | Start of the current block in the output tensor. |
| `layoutDst` | `LayoutDst const&` | Destination layout. The provided RDMA tile ignores this argument. The destination must hold the full contiguous transfer. |
| `actualCommBlockShape` | `MatrixCoord const&` | Logical shape `[rows, columns]` as two `uint32_t` values. RDMA transfers `rows × source row stride` elements, including row padding. |
| `rankIdx` | `uint32_t` | Peer rank for this transfer. |

## Constraints

RDMA transfers contiguous data using the source row stride, including row padding. The destination must hold the entire range.

## Example

```cpp
// RDMA AllGather MatMul copies full rows with padding from the specified rank.
blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape, rankIdx);
```

Referenced by · [Communication block template](comm_block.md)
