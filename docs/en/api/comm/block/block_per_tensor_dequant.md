# BlockEpilogue (Column-Wise Dequant)

[简体中文](../../../../zh/api/comm/block/block_per_tensor_dequant.md)

> [Source](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Reads the scale vector along N and broadcasts each column's scale across rows to compute `D[i, j] = C[i, j] × scale[j]`.

C is row-major INT32 and D is row-major FP16 or BF16. The scale vector can use D's element type or the [FP32 specialization](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L263).

**Operators** MatMul with dequantization · **Model** General

**Inheritance** Both partial specializations of `Catlass::Epilogue::Block::BlockEpilogue` use `AtlasA2PerTensorDequant`. A scale vector of type `GemmType<float, LayoutScale_>` selects the [FP32 scale specialization](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L263). No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`BlockEpilogue`](#blockepilogue) | Binds the scale vector and output matrix and allocates UB buffers for dequantization. |
| [`UpdateParams`](#updateparams) | Updates runtime parameters for the next block and reuses the allocated core resources. |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | Dequantizes accumulator matrix C by column and writes the result to D. |

## Template Parameters

```cpp
template <
    uint32_t UB_STAGES_, class CType_, class ScaleType_, class DType_, class TileRowBroadcastMul_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    AtlasA2PerTensorDequant<UB_STAGES_>, CType_, ScaleType_, DType_, TileRowBroadcastMul_, TileCopy_,
    EpilogueTileSwizzle_>;

template <
    uint32_t UB_STAGES_, class CType_, class LayoutScale_, class DType_, class TileRowBroadcastMul_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    AtlasA2PerTensorDequant<UB_STAGES_>, CType_, GemmType<float, LayoutScale_>, DType_, TileRowBroadcastMul_, TileCopy_,
    EpilogueTileSwizzle_>;
```

### [`BlockEpilogue`](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L38)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `CType_` | `class` | Type of MatMul result C. |
| `ScaleType_` | `class` | Column scale vector type with `VectorLayout`. |
| `LayoutScale_` | `class` | Column vector layout for FP32 scales. Use `Catlass::layout::VectorLayout`. |
| `DType_` | `class` | Element type and layout of epilogue output D. |
| `TileRowBroadcastMul_` | `class` | Broadcasts column scales across rows and multiplies elementwise. |
| `TileCopy_` | `class` | Copy implementation for one compute block. Specifies the memory levels used by inputs and results. |
| `EpilogueTileSwizzle_` | `class` | Tile traversal order within an epilogue block. |

## Runtime Parameters

### [`Params`](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L86)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ptrScale` | `__gm__ ElementScale* = nullptr` | Base address of the length-N column scale vector in GM. |
| `layoutScale` | `LayoutScale` | Scale vector layout. A column offset locates the current block. |
| `ptrD` | `__gm__ ElementD* = nullptr` | Write address for epilogue output D. |
| `layoutD` | `LayoutD` | Logical shape and strides of the matrix used to compute block addresses. |

## API Reference

### `BlockEpilogue`

**Source** [`block_per_tensor_dequant.hpp` L104](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L104) · [FP32 scales L327](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L327) · `Catlass::Epilogue::Block`

### Description

Binds the scale vector and output matrix and allocates UB buffers for dequantization.

### Declaration

```cpp
BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params = Params{});
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | UB, L1, and pipeline resources available to this core. |
| `params` | `Params const& = Params{}` | Configuration for this specialization. See Runtime Parameters for the fields. |

### Constraints

Use row-major INT32 for `C` and row-major FP16 or BF16 for `D`. The column vector `scale` must use the element type of `D` or FP32.

### Example

```cpp
// Create the dequantizer with this core's UB resources and the current output address.
BlockEpilogue epilogue(resource, params);
```

### `UpdateParams`

**Source** [`block_per_tensor_dequant.hpp` L151](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L151) · [FP32 scales L373](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L373) · `Catlass::Epilogue::Block`

### Description

Updates runtime parameters for the next block and reuses the allocated core resources.

### Declaration

```cpp
void UpdateParams(Params const& params_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Configuration for this specialization. See Runtime Parameters for the fields. |

### Constraints

Only the parameter object changes. The new scale vector must cover every column in the current block, and the output layout must match the new address.

### Example

```cpp
// Switch to the scale vector and output region for the next expert group.
epilogue.UpdateParams(nextParams);
```

### `BlockEpilogue::operator()`

**Source** [`block_per_tensor_dequant.hpp` L154](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L154) · [FP32 scales L376](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L376) · `Catlass::Epilogue::Block`

### Description

Dequantizes accumulator matrix C by column and writes the result to D.

### Declaration

```cpp
void operator()(
    GemmCoord const& blockShapeMNK, GemmCoord const& blockCoordMNK, GemmCoord const& actualBlockShapeMNK,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC, Callback&& callback = Callback{});
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockShapeMNK` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Logical full-block shape. Clip each dimension to the remaining elements at boundaries. |
| `blockCoordMNK` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Coordinates of the current task in blocks. |
| `actualBlockShapeMNK` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | Read address of the current INT32 accumulator block in GM. |
| `layoutBlockC` | `LayoutC const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `callback` | `Callback&& = Callback{}` | Call once before processing a block with nonzero K. Returns immediately if K is zero. |

### Constraints

Returns immediately if `actualBlockShapeMNK.k()` is zero. Point `gmBlockC` at the current block and pass the actual shape for a partial block.

### Example

```cpp
// After MatMul, multiply each column of the block by its scale and write D.
epilogue(blockShapeMNK, blockCoordMNK, actualBlockShapeMNK, gmBlockC, layoutBlockC);
```
