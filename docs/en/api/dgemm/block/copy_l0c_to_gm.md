# CatccosCopyL0CToGm

[简体中文](../../../../zh/api/dgemm/block/copy_l0c_to_gm.md)

> [Source](../../../../../include/catccos/dgemm/block/copy_l0c_to_gm.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

`Catlass::Gemm::Tile::CatccosCopyL0CToGm` writes accumulators from L0C to GM through Fixpipe.

**Operators** MatMul result writeback · **Model** General

**Inheritance** The `CatccosCopyL0CToGm` primary template rejects unsupported combinations. The partial specialization below targets `AtlasA2`, row-major output, and per-channel quantization. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CatccosCopyL0CToGm::operator()`](#catccoscopyl0ctogmoperator) | Dequantizes per channel and writes results to GM with optional ReLU. |

## Template Parameters

### [`CatccosCopyL0CToGm`](../../../../../include/catccos/dgemm/block/copy_l0c_to_gm.hpp#L19)

```cpp
template <
    class ArchTag, class ElementAccumulator, class GmType,
    ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT, bool ReluEnable = false>
struct CatccosCopyL0CToGm;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | This file provides the `Catlass::Arch::AtlasA2` specialization. |
| `ElementAccumulator` | `class` | Accumulator element type. |
| `GmType` | `class` | Destination type `Gemm::GemmType<ElementDst, layout::RowMajor>`. |
| `DEQUANT_GRANULARITY` | `ScaleGranularity = ScaleGranularity::NO_QUANT` | Specify `ScaleGranularity::PER_CHANNEL` explicitly. The default does not match this specialization. |
| `ReluEnable` | `bool = false` | Whether to apply ReLU at writeback. |

## API Reference

### `CatccosCopyL0CToGm::operator()`

**Source** [`copy_l0c_to_gm.hpp` L41](../../../../../include/catccos/dgemm/block/copy_l0c_to_gm.hpp#L41)

### Description

Dequantizes per channel and writes results to GM with optional ReLU.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementDst> const& dst, AscendC::LocalTensor<ElementSrc> const& src,
    AscendC::LocalTensor<uint64_t> cbufWorkspace, LayoutDst const& dstLayout,
    LayoutSrc const& srcLayout, uint8_t unitFlag = 0);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `dst` | `AscendC::GlobalTensor<ElementDst> const&` | Write origin of the result matrix in GM. |
| `src` | `AscendC::LocalTensor<ElementSrc> const&` | Accumulated results in L0C to write back. |
| `cbufWorkspace` | `AscendC::LocalTensor<uint64_t>` | Per-channel dequantization scales in L1 for Fixpipe writeback. |
| `dstLayout` | `LayoutDst const&` | Row-major GM layout providing rows, columns, and row stride for writeback. |
| `srcLayout` | `LayoutSrc const&` | `zN` layout in L0C. Fixpipe uses `stride(3) / stride(0)` as the source stride. |
| `unitFlag` | `uint8_t = 0` | Hardware synchronization flag coordinating MatMul accumulation and writeback. |

### Constraints

Use zN layout for the source and row-major layout for the destination. For per-channel quantization, `cbufWorkspace` must contain scales for the current column block.

### Example

```cpp
// Dequantize per channel with Fixpipe and write this block back to GM.
copyL0CToGm(dst, src, cbufWorkspace, dstLayout, srcLayout, unitFlag);
```
