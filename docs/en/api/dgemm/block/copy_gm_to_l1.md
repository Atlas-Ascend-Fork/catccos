# CopyGmToL1

[简体中文](../../../../zh/api/dgemm/block/copy_gm_to_l1.md)

> [Source](../../../../../include/catccos/dgemm/block/copy_gm_to_l1.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

The `VectorLayout` specialization of `Catlass::Gemm::Tile::CopyGmToL1` reads a contiguous vector from GM into L1.

**Operators** MatMul input transfers · **Model** General

**Inheritance** Partial specialization of `Catlass::Gemm::Tile::CopyGmToL1` for `GemmType<Element, layout::VectorLayout>`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CopyGmToL1::operator()`](#copygmtol1operator) | Copies a contiguous vector from GM to L1, rounding the byte count up to a multiple of 32. |

## Template Parameters

### [`CopyGmToL1`](../../../../../include/catccos/dgemm/block/copy_gm_to_l1.hpp#L19)

```cpp
template <class ArchTag, class Element>
struct CopyGmToL1<ArchTag, Gemm::GemmType<Element, layout::VectorLayout>>;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `Element` | `class` | Element type shared by the source and destination vectors. |

## API Reference

### `CopyGmToL1::operator()`

**Source** [`copy_gm_to_l1.hpp` L32](../../../../../include/catccos/dgemm/block/copy_gm_to_l1.hpp#L32)

### Description

Copies a contiguous vector from GM to L1, rounding the byte count up to a multiple of 32.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::LocalTensor<Element> const& dstTensor,
    AscendC::GlobalTensor<Element> const& srcTensor, LayoutDst const& layoutDst,
    LayoutSrc const& layoutSrc);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `dstTensor` | `AscendC::LocalTensor<Element> const&` | Write origin in L1. |
| `srcTensor` | `AscendC::GlobalTensor<Element> const&` | Read origin in GM. |
| `layoutDst` | `LayoutDst const&` | Destination `VectorLayout`. Unused by this specialization. |
| `layoutSrc` | `LayoutSrc const&` | Source `VectorLayout`. `shape(0)` specifies the element count. |

### Constraints

For vector layouts only. Both buffers must hold the aligned data. For example, copying 5 `uint64_t` elements reads and writes 64 bytes.

### Example

```cpp
// Read the scale vector from GM into L1 before multiply-accumulate.
copyGmToL1(dstTensor, srcTensor, layoutDst, layoutSrc);
```
