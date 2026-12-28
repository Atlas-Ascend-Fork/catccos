# BlockEpilogue (Per-Token Dequant and SwiGLU)

[简体中文](../../../../zh/api/epilogue/block/block_epilogue_per_token_dequant_swiglu.md)

> [Source](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Apply SwiGLU to the product. The per-token specialization dequantizes before activation.

**Operators** Dispatch GMM SwiGLU, Dispatch GMM Dequant SwiGLU, Dispatch FFN Combine · **Model** MoE

## API Index

| API | Description |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | Select the epilogue policy, input and output types and tiling. |
| [`Params`](#params) | Set the SwiGLU input tile size. |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | Allocate SwiGLU UB buffers based on the input tile shape. |
| [`UpdateParams`](#updateparams) | Switch to the next block's parameters while reusing allocated on-core resources. |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | Split each tile in two and compute `SiLU`(first half) × second half, halving the column count. |

## Template Parameters

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**Source** [`block_epilogue_per_token_dequant_swiglu.hpp` L24](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L24) · [L190](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L190)

### Description

Select SwiGLU for expert matrix products. The scaled version takes an additional FP32 scale type between `CType_` and `DType_`.

**Inheritance** Partial specialization of `Catlass::Epilogue::Block::BlockEpilogue` with no explicit base. Its first template argument specifies the [epilogue policy](../dispatch_policy.md).

### Declaration

```cpp
// Apply SwiGLU directly.
template <uint32_t UB_STAGES_, class CType_, class DType_, class TileCopy_, class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<UB_STAGES_>, CType_, DType_, TileCopy_,
    EpilogueTileSwizzle_>;

// Dequantize each token before SwiGLU.
template <
    uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<UB_STAGES_>, CType_,
    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileCopy_, EpilogueTileSwizzle_>;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of rotating UB slots, 1 or 2. |
| `CType_` | `class` | Type of the matrix product C. |
| `LayoutPerTokenScale_` | `class` | Layout of the FP32 scale vector. Only the scaled specialization uses it. |
| `DType_` | `class` | Element type and layout of output D. |
| `TileCopy_` | `class` | Copy implementation for one compute block, specifying input and output storage levels. |
| `EpilogueTileSwizzle_` | `class` | Order in which the epilogue visits tiles within a block. |

### Constraints

Both specializations require all template arguments. Set `UB_STAGES_` to 1 or 2. The example uses row-major input and horizontal tile traversal.

### Example

```cpp
// Use template arguments of the same policy to select whether to dequantize per token.
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<1>;
using Scale = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
using SwigluBlock = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, DType, TileCopy, TileScheduler>;
using DequantSwigluBlock = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, Scale, DType, TileCopy, TileScheduler>;
```

[Operator instantiation](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h#L65)

## Runtime Parameters

<a id="runtime-params"></a>

### `Params`

**Source** [`block_epilogue_per_token_dequant_swiglu.hpp` L47](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L47) · [L217](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L217)

### Description

Specify the SwiGLU input tile size for each GM read.

**Inheritance** Nested struct of `BlockEpilogue` with no explicit base.

### Declaration

```cpp
CATLASS_DEVICE Params();
CATLASS_DEVICE Params(MatrixCoord const& tileShape_);
```

### Parameters

Each constructor argument maps to the field below after removing the trailing `_`.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `tileShape` | `MatrixCoord` | `[rows, columns]` (two `uint32_t` values). Use an even width to split the input evenly. |

### Constraints

For row-major gated input, use one whole row per tile and a positive even width. The scaled specialization allocates UB for one row only.

### Example

```cpp
// Read a row of 256 values and use the first and last 128 as the two inputs.
typename DequantSwigluBlock::Params tileParams{{1, 256}};
```

## API Reference

### `BlockEpilogue`

**Source** [`block_epilogue_per_token_dequant_swiglu.hpp` L58](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L58) · [L228](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L228)

### Description

Partition UB into two inputs, intermediate activations and output according to `params.tileShape`. Both specializations use the same constructor.

### Declaration

```cpp
CATLASS_DEVICE BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | UB resources of the current core. |
| `params` | `Params const&` | Input tile rows and columns. |

### Constraints

Split the input width evenly. The scaled specialization reserves one row per UB stage, so use tile shape `[1, full input width]`.

### Example

```cpp
// Construct the epilogue for a whole row with one scale per token.
DequantSwigluBlock dequantSwiglu(resource, tileParams);
```

[Row processing example](../../../../../examples/aux_ops/group_dequant_swiglu.h#L101)

### `UpdateParams`

**Source** [`block_epilogue_per_token_dequant_swiglu.hpp` L94](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L94) · [L267](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L267)

### Description

Replace the stored [`Params`](#updateparams) for subsequent calls. UB allocation and event state are preserved.

### Declaration

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Input tile rows and columns. |

### Constraints

Keep the new tile within the original buffer capacities. Use one row and an even column count.

### Example

```cpp
// Reduce the input width from 256 to 128 and reuse the UB buffers.
typename DequantSwigluBlock::Params nextTile{{1, 128}};
dequantSwiglu.UpdateParams(nextTile);
```

### `BlockEpilogue::operator()`

**Source** [`block_epilogue_per_token_dequant_swiglu.hpp` L97](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L97) · [L270](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L270)

### Description

Split each tile into equal halves, compute `SiLU`(first half) × second half and write to `gmBlockD`. The scaled specialization multiplies both halves by the token scale first.

### Declaration

```cpp
// Apply the activation directly.
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementD> const& gmBlockD, LayoutC const& layoutBlockD,
    MatrixCoord const& actualBlockShape, Callback&& callback = Callback{});

// Dequantize before activation.
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementPerTokenScale> const& gmBlockPerTokenScale,
    LayoutPerTokenScale const& layoutBlockPerTokenScale, AscendC::GlobalTensor<ElementD> const& gmBlockD,
    LayoutC const& layoutBlockD, MatrixCoord const& actualBlockShape, Callback&& callback = Callback{});
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM base for reading matrix product C. |
| `layoutBlockC` | `LayoutC const&` | Logical matrix shape and strides used to calculate block addresses. |
| `gmBlockD` | `AscendC::GlobalTensor<ElementD> const&` | GM base for writing activation D with half the input columns. |
| `layoutBlockD` | `LayoutC const&` | Logical matrix shape and strides used to calculate block addresses. |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]` (two `uint32_t` values) gives the actual extents. The last block can be smaller. |
| `callback` | `Callback&& = Callback{}` | Called once before the first tile. |
| `gmBlockPerTokenScale` | `AscendC::GlobalTensor<ElementPerTokenScale> const&` | Contiguous `float` scales in row order. |
| `layoutBlockPerTokenScale` | `LayoutPerTokenScale const&` | Scale vector layout. The implementation uses the tile row offset directly and ignores this argument. |

### Constraints

Split contiguous elements equally. For row-wise inputs, use a full row with an even number of columns. Output has half as many columns. The scaled path reads one scale from the tile's first row. Point `gmBlockPerTokenScale` at the first row of the block.

### Example

```cpp
// Without scales, pass the product and output block directly.
swiglu(gmBlockC, layoutBlockC, gmBlockD, layoutBlockD, actualBlockShape);

// With scales, also pass the token scale vector for the current expert.
dequantSwiglu(gmBlockC, layoutBlockC, gmBlockPerTokenScale, layoutBlockPerTokenScale,
              gmBlockD, layoutBlockD, actualBlockShape);
```

[Direct activation](../../../../../examples/aux_ops/group_swiglu.h#L155) · [Scaled activation](../../../../../examples/aux_ops/group_dequant_swiglu.h#L145)

## Examples and Source Code

- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README_en.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h)
- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README_en.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h)

Depends on [epilogue policies](../dispatch_policy.md)
