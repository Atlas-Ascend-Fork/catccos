# BlockEpilogue (Per-Tensor Quant)

[简体中文](../../../../zh/api/epilogue/block/block_epilogue_per_tensor_quant.md)

> [Source](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

General block template for quantizing a tensor with one shared scale.

**Operators** Quant AllGather, Quant AllToAll · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | Select the epilogue policy, input and output types and tiling. |
| [`Params`](#params) | Specify input and output addresses and layouts. |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | Calculate the tile size from UB capacity and buffer stages and initialize quantization buffers. |
| [`UpdateParams`](#updateparams) | Switch to the next block's parameters while reusing allocated on-core resources. |
| [`CastHighToLow`](#casthightolow) | Convert high-precision results to low-precision output. |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | Multiply contiguous elements of `gmInput` by `scaleVal`, convert to the output type and write to `params.ptrD`. |

## Template Parameters

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**Source** [`block_epilogue_per_tensor_quant.hpp` L43](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L43)

### Description

Select per-tensor quantization for Quant AllGather and Quant AllToAll on Ascend 950.

**Inheritance** Partial specialization of `Catlass::Epilogue::Block::BlockEpilogue` with no explicit base. Its first template argument specifies the [epilogue policy](../dispatch_policy.md).

### Declaration

```cpp
template <
    uint32_t UB_STAGES_, bool IsDynamic_,
    class CType_,
    class DType_,
    class SType_,
    class TileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA5PerTensorQuant<UB_STAGES_, IsDynamic_>, CType_, DType_, SType_, TileSwizzle_>;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of rotating UB buffer slots. |
| `IsDynamic_` | `bool` (policy default `false`) | Compile-time flag for the quantization policy. The current implementation always takes the length from `actualBlockShape`. |
| `CType_` | `class` | Input element type and layout. The layout must be `RowMajor`. |
| `DType_` | `class` | Output element type and layout. The layout must be `RowMajor`. |
| `SType_` | `class` | Scale type. |
| `TileSwizzle_` | `class` | Reserved traversal policy. The current implementation tiles contiguous ranges. |

### Constraints

The second argument `IsDynamic_` of `EpilogueAtlasA5PerTensorQuant` defaults to `false`. Specify all remaining parameters. Use row-major layouts for `CType_` and `DType_`.

### Example

```cpp
// Quant AllToAll uses two UB stages. The operator specifies the input and output types.
using Policy = Catccos::Epilogue::EpilogueAtlasA5PerTensorQuant<2, true>;
using BlockQuant = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, InputType, OutputType, float, TileSchedulerForQuant>;
```

[Operator instantiation](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h#L83)

## Runtime Parameters

<a id="runtime-params"></a>

### `Params`

**Source** [`block_epilogue_per_tensor_quant.hpp` L75](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L75)

### Description

Store GM addresses and layouts for the quantization block.

**Inheritance** Nested struct of `BlockEpilogue` with no explicit base.

### Declaration

```cpp
CATLASS_DEVICE Params();
CATLASS_DEVICE Params(
    __gm__ ElementC* ptrC_, LayoutC const& layoutC_,
    __gm__ ElementD* ptrD_, LayoutD const& layoutD_);
```

### Parameters

Each constructor argument maps to the field below after removing the trailing `_`.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `ptrC` | `__gm__ ElementC* = nullptr` | Input address stored in the parameters. `operator()` reads from its `gmInput` argument. |
| `layoutC` | `LayoutC` | Row-major input layout. Reads contiguous elements. |
| `ptrD` | `__gm__ ElementD* = nullptr` | GM address where the current output block starts. |
| `layoutD` | `LayoutD` | Row-major output layout. Writes contiguous elements. |

### Constraints

Default construction sets both pointers to null. Set `ptrD` to the current output region before processing a nonempty block. Supply `gmInput` at call time.

### Example

```cpp
// Write this round's quantized output to the current symmetric buffer slot.
typename BlockQuant::Params quantParams{
    ptrInput, layoutInput, ptrOutput + blockOffset, layoutSymmetric};
```

## API Reference

### `BlockEpilogue`

**Source** [`block_epilogue_per_tensor_quant.hpp` L90](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L90)

### Description

Derive the tile size from UB capacity and buffer stages. Allocate input and output UB for each stage and initialize MTE and compute events.

### Declaration

```cpp
CATLASS_DEVICE BlockEpilogue(Catlass::Arch::Resource<ArchTag>& resource, Params const& params = Params{});
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB resources of the current core. |
| `params` | `Params const& = Params{}` | Input and output addresses and layouts. Writes use `ptrD`. |

### Constraints

Construction reserves the first 2 KiB of UB. The rest must fit all input and output stages and a shared scale buffer. Round the tile size down to a multiple of 64 elements and allow at least one full tile.

### Example

```cpp
// Initialize Quant AllToAll before the block loop and update the destination inside it.
BlockQuant quant(resource);
```

[Quant AllToAll initialization](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L151)

### `UpdateParams`

**Source** [`block_epilogue_per_tensor_quant.hpp` L126](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L126)

### Description

Replace the stored [`Params`](#updateparams) for subsequent calls. UB allocation and event state are preserved.

### Declaration

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Input and output addresses and layouts. Writes use `ptrD`. |

### Constraints

The new output pointer must reference sufficient GM storage. This call does not wait for the previous writeback.

### Example

```cpp
// Switch to the next symmetric segment. The next quantization writes to the new ptrD.
quant.UpdateParams(quantParams);
```

### `CastHighToLow`

**Source** [`block_epilogue_per_tensor_quant.hpp` L129](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L129)

### Description

Convert high-precision values in UB to low precision in a vector function and write to `dst`.

### Declaration

```cpp
template <typename ElementD, typename ElementScale>
static __simd_vf__ inline void CastHighToLow(
    __ubuf__ ElementD* dst, __ubuf__ ElementScale* src, const uint32_t calCount);
```

### Parameters

Function template parameters `ElementScale` and `ElementD` specify the source and destination types.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `dst` | `__ubuf__ ElementD*` | UB base for low-precision output. |
| `src` | `__ubuf__ ElementScale*` | UB base for data to convert. |
| `calCount` | `const uint32_t` | Number of valid elements. |

### Constraints

Call with `AscendC::VF_CALL`. Convert `float` to FP16, BF16, FP8 E4M3, FP8 E5M2 or HiFloat8. Convert `half` to either FP8 format or HiFloat8. Reserve tail space in both UB buffers for full-width vector accesses.

### Example

```cpp
// Convert scaled results into the output UB inside BlockEpilogue.
AscendC::VF_CALL<CastHighToLow<ElementD, ElementScale>>(outputLocal, scaleLocal, processNum);
```

[Internal quantization call](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L279)

### `BlockEpilogue::operator()`

**Source** [`block_epilogue_per_tensor_quant.hpp` L237](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L237)

### Description

Multiply `actualBlockShape` contiguous elements of `gmInput` by one `scaleVal`, convert and write to `params.ptrD`.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    uint32_t const& actualBlockShape,
    AscendC::GlobalTensor<ElementCompute> const& gmInput,
    ElementScale const& scaleVal,
    Callback&& callback = Callback{});
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `actualBlockShape` | `uint32_t const&` | Total elements to process. Zero executes only the callback. |
| `gmInput` | `AscendC::GlobalTensor<ElementCompute> const&` | Start of the current input block. |
| `scaleVal` | `ElementScale const&` | Multiplier shared by the entire tensor. |
| `callback` | `Callback&& = Callback{}` | Called once before checking the length or reading input. |

### Constraints

Use contiguous GM ranges. The function uses element offsets. Split the call at row padding. A zero length still calls the callback once.

### Example

```cpp
// Read the scale for this destination rank and notify the communication core after quantization.
auto scaleVal = gmScales.GetValue(processRankIdx);
quant(actualBlockSize, gmInput[srcOffset], scaleVal);
```

[Quant AllToAll block processing](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L184)

## Examples and Source Code

- [`ascend950_quant_allgather`](../../../../../examples/ascend950_quant_allgather/README_en.md) · [`quant_allgather_device.h`](../../../../../examples/ascend950_quant_allgather/quant_allgather_device.h)
- [`ascend950_quant_alltoall`](../../../../../examples/ascend950_quant_alltoall/README_en.md) · [`quant_alltoall_device.h`](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h)

Depends on [epilogue policies](../dispatch_policy.md)
