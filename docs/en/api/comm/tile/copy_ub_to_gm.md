# CopyUb2Gm

[简体中文](../../../../zh/api/comm/tile/copy_ub_to_gm.md)

> [Source](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`copy_ub_to_gm.hpp` L41](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp#L41) · `Catccos::Comm::Tile`

## Description

The [Atlas A2 specialization](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp#L28) reads one element from each row of row-major UB data and writes a contiguous vector in GM. Element types must match.

**Operators** Remote data splitting, block copies · **Model** General

**Inheritance** `CopyUb2Gm` selects a partial specialization by architecture, source type, and destination type. `Element` is common to input and output. No explicit base class.

## Signature

```cpp
template <class ArchTag, class GmSrcType, class GMDstType>
struct CopyUb2Gm;

template <typename Element>
struct CopyUb2Gm<
    Arch::AtlasA2, Gemm::GemmType<Element, Catlass::layout::RowMajor>,
    Gemm::GemmType<Element, Catlass::layout::VectorLayout>> {
    void operator()(
        AscendC::GlobalTensor<Element> const& dstTensor, AscendC::LocalTensor<Element> const& srcTensor,
        LayoutDst const& layoutDst, LayoutSrc const& layoutSrc);
};
```

## Parameters

### Template Parameters

### [`CopyUb2Gm`](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp#L22)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | This specialization uses `Arch::AtlasA2`. |
| `GmSrcType` | `class` | Source type in UB with `RowMajor` layout. |
| `GMDstType` | `class` | Destination type in GM with `VectorLayout`. |
| `Element` | `typename` | Element type determined jointly by source and destination types in this partial specialization. |

### Copy Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<Element> const&` | Start of the current block in the output tensor. |
| `srcTensor` | `AscendC::LocalTensor<Element> const&` | Start of the current block in the input tensor. |
| `layoutDst` | `LayoutDst const&` | Destination vector layout. `shape(0)` gives the element count to write. |
| `layoutSrc` | `LayoutSrc const&` | Source matrix layout. Row stride and valid column count determine the transfer gap. |

## Constraints

Only for the `AtlasA2` row-major to vector specialization. Element types must match. Each source row supplies one output element.

## Example

```cpp
// Write one per-token scale from each row to a contiguous GM vector.
copyUbToGm(gmScales, ubScales, layoutVector, layoutRows);
```

Referenced by · [Dual-output tile copy policy](tile_remote_chunk_copy.md)
