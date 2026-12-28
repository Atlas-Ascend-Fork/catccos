# BlockEpilogue (Per-Token Dequant)

[简体中文](../../../../zh/api/epilogue/block/block_epilogue_per_token_dequant.md)

> [Source](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Block implementation of per-token dequantization for MatMul Dequant ReduceScatter Write on Atlas A2 and Atlas A3.

**Operators** MatMul Dequant ReduceScatter · **Model** Dense

## API Index

| API | Description |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | Select the epilogue policy, input and output types and tiling. |
| [`Params`](#params) | Specify per-column and per-token scale vectors. |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | Initialize UB for inputs, both scales, intermediate results and outputs. |
| [`UpdateParams`](#updateparams) | Switch to the next block's parameters while reusing allocated on-core resources. |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | Apply per-column and per-token scales to the matrix product and write it back. |

## Template Parameters

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**Source** [`block_epilogue_per_token_dequant.hpp` L27](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L27)

### Description

Dequantize the Int32 product by column and token before ReduceScatter writeback.

**Inheritance** Partial specialization of `Catlass::Epilogue::Block::BlockEpilogue` with no explicit base. Its first template argument specifies the [epilogue policy](../dispatch_policy.md).

### Declaration

```cpp
template <
    uint32_t UB_STAGES_, class CType_, class LayoutScale_, class LayoutPerTokenScale_, class DType_,
    class TileRowBroadcastMul_, class TileBroadcastOneBlk_, class TileOneBlkColumnBroadcastMul_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantWithDst<UB_STAGES_>, CType_, Gemm::GemmType<float, LayoutScale_>,
    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileRowBroadcastMul_, TileBroadcastOneBlk_,
    TileOneBlkColumnBroadcastMul_, TileCopy_, EpilogueTileSwizzle_>;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of rotating UB buffer slots. |
| `CType_` | `class` | Row-major input matrix of `int32_t` elements. |
| `LayoutScale_` | `class` | Per-column scale layout. Must be `layout::VectorLayout`. |
| `LayoutPerTokenScale_` | `class` | Per-token scale layout. Must be `layout::VectorLayout`. |
| `DType_` | `class` | Row-major output matrix of `half` or `bfloat16_t` elements. |
| `TileRowBroadcastMul_` | `class` | Broadcast column scales across rows and multiply the input elementwise. |
| `TileBroadcastOneBlk_` | `class` | Broadcast a row scale across one block. |
| `TileOneBlkColumnBroadcastMul_` | `class` | Apply broadcast row scales across columns. |
| `TileCopy_` | `class` | Copy implementation for one compute block, specifying input and output storage levels. |
| `EpilogueTileSwizzle_` | `class` | Order in which the epilogue visits tiles within a block. |

### Constraints

All template arguments are required. Both broadcast multiplies use the same `TileShape` with `TileBroadcastOneBlk_::COMPUTE_LENGTH` rows. All input, output and FP32 intermediate stages must fit in UB.

### Example

```cpp
// Two FP32 vectors supply the column and row scales.
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantWithDst<2>;
using Scale = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
using Dequant = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, Scale, Scale, DType, TileRowBroadcastMul,
    TileBroadcastOneBlk, TileOneBlkColumnBroadcastMul, TileCopy, EpilogueTileSwizzle>;
```

[Operator instantiation](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L93)

## Runtime Parameters

<a id="runtime-params"></a>

### `Params`

**Source** [`block_epilogue_per_token_dequant.hpp` L86](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L86)

### Description

Store column and row scale vectors for the full matrix.

**Inheritance** Nested struct of `BlockEpilogue` with no explicit base.

### Declaration

```cpp
CATLASS_HOST_DEVICE Params();
CATLASS_HOST_DEVICE Params(
    __gm__ ElementScale* ptrScale_, LayoutScale const& layoutScale_,
    __gm__ ElementPerTokenScale* ptrPerTokenScale_,
    LayoutPerTokenScale const& layoutPerTokenScale_);
```

### Parameters

Each constructor argument maps to the field below after removing the trailing `_`.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `ptrScale` | `__gm__ ElementScale* = nullptr` | GM base of the column scale vector, one `float` per column. |
| `layoutScale` | `LayoutScale` | Column scale vector layout, indexed by column. |
| `ptrPerTokenScale` | `__gm__ ElementPerTokenScale* = nullptr` | GM base of the token scale vector, one `float` per row. |
| `layoutPerTokenScale` | `LayoutPerTokenScale` | Token scale vector layout, indexed by row. |

### Constraints

Default construction sets pointers to null. For an `[M, N]` matrix, provide scales for all N columns and M rows before dequantization.

### Example

```cpp
// Describe the two FP32 scale vectors using the full matrix extents.
typename Dequant::Params scales{
    ptrScale, Catlass::layout::VectorLayout{n},
    ptrPerTokenScale, Catlass::layout::VectorLayout{m}};
```

## API Reference

### `BlockEpilogue`

**Source** [`block_epilogue_per_token_dequant.hpp` L107](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L107)

### Description

Initialize UB buffers and pipeline events for the input, both scale vectors, intermediate results and output.

### Declaration

```cpp
CATLASS_DEVICE BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params = Params{});
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | UB resources of the current core. |
| `params` | `Params const& = Params{}` | Addresses and layouts of the column and token scales. |

### Constraints

All tile workspaces must fit simultaneously in local UB. With default `Params{}`, pass the actual scales via [`UpdateParams`](#updateparams) before the first computation.

### Example

```cpp
// Bind both scale vectors before the ReduceScatter block loop.
Dequant dequantEpilogue(resource, params.dequantParams);
```

[Dequantization initialization](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L288)

### `UpdateParams`

**Source** [`block_epilogue_per_token_dequant.hpp` L160](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L160)

### Description

Replace the stored [`Params`](#updateparams) for subsequent calls. UB allocation and event state are preserved.

### Declaration

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Addresses and layouts of the column and token scales. |

### Constraints

The types and layouts of both scale vectors must match the specialization. When switching vectors, measure block offsets from their new bases.

### Example

```cpp
// Use new column and token scale vectors for the next matrix.
dequantEpilogue.UpdateParams(scales);
```

### `BlockEpilogue::operator()`

**Source** [`block_epilogue_per_token_dequant.hpp` L163](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L163)

### Description

Compute `C[i, j] × ptrScale[j] × ptrPerTokenScale[i]`, convert and write to `gmBlockD`. Indices `i` and `j` refer to the full matrix.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    MatrixCoord const& blockOffset, MatrixCoord const& actualBlockShape,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementD> const& gmBlockD, LayoutD const& layoutBlockD, Callback&& callback = Callback{});
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[row offset, column offset]` in the full matrix (two `uint32_t` values), used to locate both scales. |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]` (two `uint32_t` values) gives the actual extents. The last block can be smaller. |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM base of the current input block. Add only offsets within the block when reading. |
| `layoutBlockC` | `LayoutC const&` | Logical matrix shape and strides used to calculate block addresses. |
| `gmBlockD` | `AscendC::GlobalTensor<ElementD> const&` | GM base of the current output block. Add only offsets within the block when writing. |
| `layoutBlockD` | `LayoutD const&` | Logical matrix shape and strides used to calculate block addresses. |
| `callback` | `Callback&& = Callback{}` | Callback from the caller to connect adjacent pipeline stages. |

### Constraints

Both `gmBlockC` and `gmBlockD` start at the current block. Use `blockOffset` only for the scale vectors and include the global row offset of the destination rank.

### Example

```cpp
// Include the destination rank's starting row in the scale offset and write dequantized data to symmetric memory.
dequantEpilogue(blockOffsetDst + targetRankOffset, actualCommBlockShape,
                gmBlockC, layoutBlockC, gmBlockSymmetric, layoutBlockSymmetric);
```

[Writeback before ReduceScatter](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L339)

## Examples and Source Code

- [`matmul_dequant_reduce_scatter_write`](../../../../../examples/matmul_dequant_reduce_scatter_write/README_en.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)
