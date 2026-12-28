# CopyInt4GmToUbRowMajor / CopyInt4UbToGmRowMajor

[简体中文](../../../../zh/api/comm/tile/copy_int4_rowmajor.md)

> [Source](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Transfers packed INT4 data between GM and UB by row.

**Operators** W4A4 MatMul, INT4 communication · **Model** General

These are standalone functions in `Catccos::Comm::Tile` with no template parameters.

## API Index

| API | Description |
| --- | --- |
| [`Int4GmVoidAddr`](#int4gmvoidaddr) | Gets the raw GM address of an INT4 tensor. |
| [`Int4PackedRowBytes`](#int4packedrowbytes) | Computes packed bytes per row from the logical column count. |
| [`Int4TightRowByteStride`](#int4tightrowbytestride) | Converts a packed INT4 row stride to bytes. |
| [`CopyInt4GmToUbRowMajor`](#copyint4gmtoubrowmajor) | Copies a row-major INT4 matrix from GM to this core's UB. |
| [`CopyInt4UbToGmRowMajor`](#copyint4ubtogmrowmajor) | Writes the packed INT4 matrix from UB back to GM. |

## API Reference

### `Int4GmVoidAddr`

**Source** [`copy_int4_rowmajor.hpp` L24](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L24) · `Catccos::Comm::Tile`

### Description

Gets the raw GM address of an INT4 tensor.

### Declaration

```cpp
__gm__ void* Int4GmVoidAddr(AscendC::GlobalTensor<AscendC::int4b_t> const& tensor);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `tensor` | `AscendC::GlobalTensor<AscendC::int4b_t> const&` | INT4 tensor to access. |

### Constraints

Pass a valid INT4 tensor in GM. This only retrieves its address, without allocating space or converting elements.

### Example

```cpp
// Get the GM origin for bytewise INT4 transfers.
auto ptr = Int4GmVoidAddr(gmInt4);
```

### `Int4PackedRowBytes`

**Source** [`copy_int4_rowmajor.hpp` L30](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L30) · `Catccos::Comm::Tile`

### Description

Computes packed bytes per row from the logical column count.

### Declaration

```cpp
uint32_t Int4PackedRowBytes(uint32_t logicalCols);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `logicalCols` | `uint32_t` | Valid logical INT4 elements per row. |

### Constraints

Pass the logical column count. Each INT4 occupies 4 bits. The result is in bytes.

### Example

```cpp
// Pack 128 INT4 elements into 64 bytes.
auto bytes = Int4PackedRowBytes(128);
```

### `Int4TightRowByteStride`

**Source** [`copy_int4_rowmajor.hpp` L38](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L38) · `Catccos::Comm::Tile`

### Description

Converts a packed INT4 row stride to bytes.

### Declaration

```cpp
uint32_t Int4TightRowByteStride(uint32_t logicalRowStride);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `logicalRowStride` | `uint32_t` | Distance between consecutive row starts in logical INT4 elements. |

### Constraints

Pass the layout's logical row stride including padding. Avoid converting a byte stride twice.

### Example

```cpp
// Compute the byte stride between GM rows for DMA.
auto pitch = Int4TightRowByteStride(layoutGm.stride(0));
```

### `CopyInt4GmToUbRowMajor`

**Source** [`copy_int4_rowmajor.hpp` L41](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L41) · `Catccos::Comm::Tile`

### Description

Copies a row-major INT4 matrix from GM to this core's UB.

### Declaration

```cpp
void CopyInt4GmToUbRowMajor(
    AscendC::LocalTensor<AscendC::int4b_t> const& dstTensor, AscendC::GlobalTensor<AscendC::int4b_t> const& srcTensor,
    RowMajor const& layoutDst, RowMajor const& layoutSrc);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `dstTensor` | `AscendC::LocalTensor<AscendC::int4b_t> const&` | Start of the current block in the output tensor. |
| `srcTensor` | `AscendC::GlobalTensor<AscendC::int4b_t> const&` | Start of the current block in the input tensor. |
| `layoutDst` | `RowMajor const&` | Row-major destination layout with row stride in logical INT4 elements. |
| `layoutSrc` | `RowMajor const&` | Row-major source layout with row stride in logical INT4 elements. |

### Constraints

Both layouts must be row-major. The GM stride must cover valid columns and the UB stride must be 32-byte aligned.

### Example

```cpp
// Read the packed INT4 block before passing it to the next pipeline stage.
CopyInt4GmToUbRowMajor(ubTile, gmTile, layoutUb, layoutGm);
```

### `CopyInt4UbToGmRowMajor`

**Source** [`copy_int4_rowmajor.hpp` L57](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L57) · `Catccos::Comm::Tile`

### Description

Writes the packed INT4 matrix from UB back to GM.

### Declaration

```cpp
void CopyInt4UbToGmRowMajor(
    AscendC::GlobalTensor<AscendC::int4b_t> const& dstTensor, AscendC::LocalTensor<AscendC::int4b_t> const& srcTensor,
    RowMajor const& layoutDst, RowMajor const& layoutSrc);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<AscendC::int4b_t> const&` | Start of the current block in the output tensor. |
| `srcTensor` | `AscendC::LocalTensor<AscendC::int4b_t> const&` | Start of the current block in the input tensor. |
| `layoutDst` | `RowMajor const&` | Row-major destination layout with row stride in logical INT4 elements. |
| `layoutSrc` | `RowMajor const&` | Row-major source layout with row stride in logical INT4 elements. |

### Constraints

The destination layout determines valid rows and columns. Align the UB stride to 32 bytes. The GM stride must cover the valid row width.

### Example

```cpp
// Write each UB row's valid bytes back to tightly packed GM.
CopyInt4UbToGmRowMajor(gmTile, ubTile, layoutGm, layoutUb);
```

Referenced by · [Cross-rank tile copy](tile_remote_copy.md) · [AllGather MatMul W4A4](../../dgemm/kernel/allgather_matmul_w4a4.md)
