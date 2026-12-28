# BlockEpilogue (Register-Based SwiGLU)

[简体中文](../../../../zh/api/epilogue/block/block_epilogue_regbase_swiglu.md)

> [Source](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Block implementation of SwiGLU for Dispatch FFN Combine on Ascend 950PR&950DT series products.

**Operators** Ascend 950 Dispatch FFN Combine · **Model** MoE

## API Index

| API | Description |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | Select the epilogue policy, input and output types and tiling. |
| [`Params`](#params) | Set the input tile width. The policy determines the row count. |
| [`ComputeFromUb`](#computefromub) | Compute `dstTensor = SiLU(firstTensor) × secondTensor` elementwise in UB. |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | Allocate UB for BF16 inputs and activations and initialize pipeline events. |
| [`UpdateParams`](#updateparams) | Switch to the next block's parameters while reusing allocated on-core resources. |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | Split each row evenly and write `SiLU`(first half) × second half to GM. |

## Template Parameters

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**Source** [`block_epilogue_regbase_swiglu.hpp` L93](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L93)

### Description

Select register-based SwiGLU for BF16 on Ascend 950. Call the static method directly for UB inputs. For GM inputs, use an object to load, compute and write back.

**Inheritance** Partial specialization of `Catlass::Epilogue::Block::BlockEpilogue` with no explicit base. Its first template argument specifies the [epilogue policy](../dispatch_policy.md).

### Declaration

```cpp
template <
    uint32_t UB_STAGES_, uint32_t TILE_M_, class CType_, class DType_, class TileCopy_, class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAscend950RegBaseSwiglu<UB_STAGES_, TILE_M_>, CType_, DType_, TileCopy_,
    EpilogueTileSwizzle_>;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB slot count, 1 or 2. |
| `TILE_M_` | `uint32_t` (policy default 1) | Rows per tile. Must be positive. |
| `CType_` | `class` | Input matrix type with `bfloat16_t` elements. |
| `DType_` | `class` | Output matrix type with `bfloat16_t` elements. |
| `TileCopy_` | `class` | Copy implementation for one compute block, specifying input and output storage levels. |
| `EpilogueTileSwizzle_` | `class` | Order in which the epilogue visits tiles within a block. |

### Constraints

`TILE_M_`, the second parameter of `EpilogueAscend950RegBaseSwiglu`, defaults to 1. Specify all others. Set `UB_STAGES_` to 1 or 2 and `TILE_M_` to a positive value. Only `__NPU_ARCH__ == 3510` executes the register path.

### Example

```cpp
// Dispatch FFN Combine uses two stages and up to eight rows per tile.
using Policy = Catccos::Epilogue::EpilogueAscend950RegBaseSwiglu<2, 8>;
using SwigluBlock = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, SwigluDType, SwigluTileCopy, SwigluTileScheduler>;
```

[Operator instantiation](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h#L167)

## Runtime Parameters

<a id="runtime-params"></a>

### `Params`

**Source** [`block_epilogue_regbase_swiglu.hpp` L119](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L119)

### Description

Specify the input width of a SwiGLU tile loaded from GM.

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
| `tileShape` | `MatrixCoord` | `[rows, columns]` (two `uint32_t` values). `Params(tileShape_)` takes the row count from `TILE_M_` and the width from `tileShape_.column()`. |

### Constraints

Pass a positive even width. Construction ignores the supplied row count and uses `TILE_M_` from the policy.

### Example

```cpp
// The tile has 256 input columns and 128 output columns.
typename SwigluBlock::Params tileParams{{SwigluBlock::TILE_M, 256}};
```

## API Reference

### `ComputeFromUb`

**Source** [`block_epilogue_regbase_swiglu.hpp` L130](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L130)

### Description

Compute `dstTensor = SiLU(firstTensor) × secondTensor` elementwise on two UB inputs. Use FP32 intermediates and store BF16 results in UB.

### Declaration

```cpp
CATLASS_DEVICE static void ComputeFromUb(
    AscendC::LocalTensor<ElementD> dstTensor, AscendC::LocalTensor<ElementC> firstTensor,
    AscendC::LocalTensor<ElementC> secondTensor, uint16_t m, uint32_t h, uint32_t srcStride, uint32_t dstStride);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `dstTensor` | `AscendC::LocalTensor<ElementD>` | BF16 output tensor in UB. |
| `firstTensor` | `AscendC::LocalTensor<ElementC>` | First BF16 input, to which SiLU is applied. |
| `secondTensor` | `AscendC::LocalTensor<ElementC>` | Second BF16 input, multiplied elementwise by the activated first input. |
| `m` | `uint16_t` | Number of valid rows to process. |
| `h` | `uint32_t` | Elements per row participating in the gated activation. |
| `srcStride` | `uint32_t` | Row stride shared by both inputs, in elements. |
| `dstStride` | `uint32_t` | Output row stride in elements. |

### Constraints

Both inputs and the output use BF16. `srcStride` and `dstStride` must each span at least `h` elements per row. The caller synchronizes input readiness and output consumption.

### Example

```cpp
// The gate and up projections are already in UB. Reuse the gate region for output.
auto ubOut = ubGate;
SwigluBlock::ComputeFromUb(ubOut, ubGate, ubUp, tileM, tileN, kUbTileNAlign, kUbTileNAlign);
```

[Activation in UB](../../../../../examples/aux_ops/ascend950_swiglu_from_ub.h#L181)

### `BlockEpilogue`

**Source** [`block_epilogue_regbase_swiglu.hpp` L155](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L155)

### Description

Allocate UB for the BF16 input from GM and the activation output. Initialize input and output pipeline events.

### Declaration

```cpp
CATLASS_DEVICE BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | UB resources of the current core. |
| `params` | `Params const&` | Input tile shape with row count determined by `TILE_M_`. |

### Constraints

Use a positive even width. Each input stage holds `TILE_M_ × input columns` elements and each output stage holds half that. Align both regions to 32 bytes. All stages must fit in local UB.

### Example

```cpp
// For GM input, initialize with the compile-time row count and current input width.
SwigluBlock swiglu(resource, tileParams);
```

### `UpdateParams`

**Source** [`block_epilogue_regbase_swiglu.hpp` L191](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L191)

### Description

Replace the stored [`Params`](#updateparams) for subsequent calls. UB allocation and event state are preserved.

### Declaration

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Input tile shape with row count determined by `TILE_M_`. |

### Constraints

`TILE_M_` sets the row count. The new width must be positive, even and no larger than the original allocation.

### Example

```cpp
// Use a narrower input block and keep the policy's row count.
typename SwigluBlock::Params nextTile{{SwigluBlock::TILE_M, 128}};
swiglu.UpdateParams(nextTile);
```

### `BlockEpilogue::operator()`

**Source** [`block_epilogue_regbase_swiglu.hpp` L194](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L194)

### Description

Load a tile from GM, compute `SiLU`(first half) × second half per row and write to `gmBlockD`. Output retains the row count and halves the width.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementD> const& gmBlockD, LayoutC const& layoutBlockD,
    MatrixCoord const& actualBlockShape, Callback&& callback = Callback{});
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM base for reading matrix product C. |
| `layoutBlockC` | `LayoutC const&` | Logical matrix shape and strides used to calculate block addresses. |
| `gmBlockD` | `AscendC::GlobalTensor<ElementD> const&` | Destination for epilogue output D. |
| `layoutBlockD` | `LayoutC const&` | Logical matrix shape and strides used to calculate block addresses. |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]` (two `uint32_t` values) gives the actual extents. The last block can be smaller. |
| `callback` | `Callback&& = Callback{}` | Called once before the first tile. |

### Constraints

Pass the input block shape. Every valid tile must have an even width. When each row stores the gate and up projections in separate halves, use the full row width.

### Example

```cpp
// Process eight rows of 256 inputs and write back 8 × 128 BF16 elements.
Catlass::MatrixCoord inputShape{8, 256};
swiglu(gmBlockC, layoutBlockC, gmBlockD, layoutBlockD, inputShape);
```

## Examples and Source Code

- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)

Depends on [epilogue policies](../dispatch_policy.md)
