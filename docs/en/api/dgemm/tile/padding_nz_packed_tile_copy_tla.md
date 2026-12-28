# PaddingNZPackedTileCopyTla

[简体中文](../../../../zh/api/dgemm/tile/padding_nz_packed_tile_copy_tla.md)

> [Source](../../../../../include/catccos/dgemm/tile/padding_nz_packed_tile_copy_tla.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`PaddingNZPackedTileCopyTla`](../../../../../include/catccos/dgemm/tile/padding_nz_packed_tile_copy_tla.hpp#L21)

## Description

Tile implementation of NZ padding and copies for MatMul AllReduce on Atlas A2 and Atlas A3.

**Operators** Shallow-fusion MatMul AllReduce · **Model** Dense

Select padding independently for A and B. For padded inputs, choose zN or nZ based on the source layout and reuse the CATLASS L1 destination layout. Obtain the copy types through `CopyGmToL1A` and `CopyGmToL1B`.

## Signature

**Inheritance** `Catccos::DGemm::Tile::PaddingNZPackedTileCopyTla` publicly derives from `Catlass::Gemm::Tile::PaddingPackedTileCopyTla`. It reuses the L1 tensors and layouts and selects the two copy types independently.

```cpp
template <
    class ArchTag, class TensorA, class LayoutTagA, class TensorB, class LayoutTagB, class TensorC, class LayoutTagC,
    class TensorBias = void, class LayoutTagBias = void, bool IS_PADDING_A = false, bool IS_PADDING_B = false>
struct PaddingNZPackedTileCopyTla : Catlass::Gemm::Tile::PaddingPackedTileCopyTla<
    ArchTag, TensorA, LayoutTagA, TensorB, LayoutTagB, TensorC, LayoutTagC,
    TensorBias, LayoutTagBias, IS_PADDING_A, IS_PADDING_B> { /* See type aliases below. */ };
```

## Parameters

### Template Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | Architecture tag selecting available instructions and copies. |
| `TensorA` | `class` | Type of the left matrix A. |
| `LayoutTagA` | `class` | Storage layout tag for matrix A. |
| `TensorB` | `class` | Type of the right matrix B. |
| `LayoutTagB` | `class` | Storage layout tag for matrix B. |
| `TensorC` | `class` | Type of the matrix product C. |
| `LayoutTagC` | `class` | Storage layout tag for output matrix C. |
| `TensorBias` | `class = void` | Bias type. Use void to disable bias in specializations that support it. |
| `LayoutTagBias` | `class = void` | Storage layout tag for the bias matrix, or `void` when bias is disabled. |
| `IS_PADDING_A` | `bool = false` | Whether to load the input from GM in a padded NZ layout. |
| `IS_PADDING_B` | `bool = false` | Whether to load the input from GM in a padded NZ layout. |

## Constraints

When `IS_PADDING_A` or `IS_PADDING_B` is enabled, the corresponding GM input must already use the selected padded NZ layout. The flag selects the read path and leaves GM data unchanged.

## Example

```cpp
// Read A and B from GM into L1 using the selected workspace layout for MatMul AllReduce.
using TileCopy = Catccos::DGemm::Tile::PaddingNZPackedTileCopyTla<
    ArchTag, TensorWA, LayoutTagA, TensorWB, LayoutTagB, TensorC, LayoutTagC,
    void, void, PaddingAEnabled, PaddingBEnabled>;
using CopyA = typename TileCopy::CopyGmToL1A;
using CopyB = typename TileCopy::CopyGmToL1B;
```

- [`matmul_allreduce_shallow_fusion`](../../../../../examples/matmul_allreduce_shallow_fusion/README_en.md) · [`matmul_allreduce_shallow_fusion_device.h`](../../../../../examples/matmul_allreduce_shallow_fusion/matmul_allreduce_shallow_fusion_device.h)
