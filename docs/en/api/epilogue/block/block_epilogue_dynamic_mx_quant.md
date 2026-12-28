# MxQuantTraits and MX Quantization Functions

[简体中文](../../../../zh/api/epilogue/block/block_epilogue_dynamic_mx_quant.md)

> [Source](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

`Catccos::Epilogue::Block::mx_quant_detail` provides type checks, rounding and packing for MX quantization.

**Operators** MX Quant AllGather · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`MxQuantTraits`](#mxquanttraits) | Select the compute type, register width and exponent mask from the input type. |
| [`GetTargetEmaxField`](#gettargetemaxfield) | Return the preset exponent for FP4 E2M1 or 0 for other types. |
| [`IsFp4Type`](#isfp4type) | Check whether `DstType` is FP4. |
| [`IsFp8Type`](#isfp8type) | Check whether `DstType` is FP8. |
| [`CalcElementInner`](#calcelementinner) | Round active FP32 register elements in place, preserving negative zero. |
| [`CalcElementQuant`](#calcelementquant) | Multiply active elements by the reciprocal scale, convert and pack into a byte register. |

## Template Parameters

<a id="traits"></a>

### `MxQuantTraits`

**Source** [`block_epilogue_dynamic_mx_quant.hpp` L39](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L39) · [L42](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L42) · [L60](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L60)

### Description

Derive `CalcType`, the bitwise type `IntCalcType`, elements per register `VF_LEN` and exponent constants for each target format from the input type.

**Inheritance** No explicit base. The primary template is only declared. Full specializations exist for `bfloat16_t` and `half`.

### Declaration

```cpp
template <typename T>
struct MxQuantTraits;

template <> struct MxQuantTraits<bfloat16_t>;
template <> struct MxQuantTraits<half>;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `T` | `typename` | Input element type selecting the register width and intermediate type. |

| `T` | `CalcType` | `IntCalcType` | `VF_LEN` |
| --- | --- | --- | --- |
| `bfloat16_t` | `bfloat16_t` | `uint16_t` | 128 |
| `half` | `float` | `uint32_t` | 64 |

### Constraints

`T` has no default. Select a defined specialization to access its members. Convert `half` inputs to FP32 before processing exponent bits.

### Example

```cpp
// Select the exponent mask and register width for MX Quant AllGather based on input type.
using Traits = Catccos::Epilogue::Block::mx_quant_detail::MxQuantTraits<half>;
constexpr auto expMask = Traits::EXP_MASK;
constexpr uint32_t count = Traits::VF_LEN;
```

[Type selection in CommBlockMxQuant](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L57)

## API Reference

### `GetTargetEmaxField`

**Source** [`block_epilogue_dynamic_mx_quant.hpp` L77](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L77)

### Description

Return the BF16 exponent constant `0x0100` when `DstType` is `float4_e2m1x2_t`, otherwise 0.

### Declaration

```cpp
template <typename DstType, typename IntCalcType>
__aicore__ inline constexpr IntCalcType GetTargetEmaxField();
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `DstType` | `typename` | Destination element type to test. |
| `IntCalcType` | `typename` | Integer return type. |

No runtime parameters.

### Constraints

This function uses the BF16 constant. For FP32 or other destination formats, select the appropriate `MxQuantTraits` constant by input type.

### Example

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// Get the target exponent bits for BF16 to FP4 E2M1 conversion.
constexpr auto emax = mx::GetTargetEmaxField<float4_e2m1x2_t, uint16_t>();
```

[Exponent selection for four output types](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L68)

### `IsFp4Type`

**Source** [`block_epilogue_dynamic_mx_quant.hpp` L87](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L87)

### Description

Return a compile-time boolean indicating whether the destination packs two 4-bit FP4 elements per byte.

### Declaration

```cpp
template <typename DstType>
__aicore__ inline constexpr bool IsFp4Type();
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `DstType` | `typename` | Destination element type to test. |

No runtime parameters.

### Constraints

Only `float4_e2m1x2_t` and `float4_e1m2x2_t` return `true`. The comparison retains `const` and reference qualifiers.

### Example

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// Determine the elements per byte from the output format.
constexpr uint32_t packRatio = mx::IsFp4Type<float4_e2m1x2_t>() ? 2 : 1;
```

[Packing ratio in CommBlockMxQuant](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L61)

### `IsFp8Type`

**Source** [`block_epilogue_dynamic_mx_quant.hpp` L93](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L93)

### Description

Return a compile-time boolean indicating whether the destination is a supported FP8 data type.

### Declaration

```cpp
template <typename DstType>
__aicore__ inline constexpr bool IsFp8Type();
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `DstType` | `typename` | Destination element type to test. |

No runtime parameters.

### Constraints

Only `float8_e4m3_t` and `float8_e5m2_t` return `true`. The scale type `float8_e8m0_t` returns `false`.

### Example

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// Restrict quantized output to supported FP8 data formats.
static_assert(mx::IsFp8Type<float8_e4m3_t>());
```

### `CalcElementInner`

**Source** [`block_epilogue_dynamic_mx_quant.hpp` L103](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L103)

### Description

Round masked FP32 elements in place, preserving negative zero. E2M1 adjusts the step by exponent. Other paths use 0.25.

### Declaration

```cpp
template <AscendC::RoundMode roundMode, typename OutType, typename RegFloat, typename RegInt32, typename MaskT>
__aicore__ inline void CalcElementInner(RegFloat& in, RegInt32& maxEle, MaskT mask);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `roundMode` | `AscendC::RoundMode` | Compile-time rounding mode for register conversion or truncation. |
| `OutType` | `typename` | Compile-time destination type selecting the conversion path. |

The compiler deduces `RegFloat`, `RegInt32` and `MaskT` from the arguments.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `in` | `RegFloat&` | Input and output register. Active elements change in place. |
| `maxEle` | `RegInt32&` | The FP32 E2M1 path uses this register in a bitwise AND with the input to extract exponent bits. |
| `mask` | `MaskT` | Mask selecting active lanes. |

### Constraints

Call during vector register computation. Treat `in` as `RegTensor<float>` and `maxEle` as `RegTensor<int32_t>`. For E2M1, initialize `maxEle` with the FP32 exponent mask `0x7F800000`.

### Example

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// Load FP32 data x into a vector register and select active elements with mask.
AscendC::MicroAPI::RegTensor<int32_t> expMask;
AscendC::MicroAPI::Duplicate(expMask, 0x7F800000);
mx::CalcElementInner<AscendC::RoundMode::CAST_RINT, float4_e2m1x2_t>(x, expMask, mask);
```

### `CalcElementQuant`

**Source** [`block_epilogue_dynamic_mx_quant.hpp` L148](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L148)

### Description

Multiply `in` by the reciprocal scale, convert to the target format and pack into byte register `out`. This modifies `in`.

### Declaration

```cpp
template <
    AscendC::RoundMode roundMode, typename OutType, typename CalcType, typename IntCalcType, typename RegCalc,
    typename RegICT, typename RegU8, typename MaskT>
__aicore__ inline void CalcElementQuant(RegCalc& in, RegICT& scaleReprocal, RegICT& maxEle, RegU8& out, MaskT mask);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `roundMode` | `AscendC::RoundMode` | Compile-time rounding mode for register conversion or truncation. |
| `OutType` | `typename` | Compile-time destination type selecting the conversion path. |
| `CalcType` | `typename` | Compute type. Use `bfloat16_t` for BF16 and convert FP16 inputs to `float` first. |
| `IntCalcType` | `typename` | Integer type matching the width of `CalcType`, either `uint16_t` or `uint32_t`. |

The compiler deduces `RegCalc`, `RegICT`, `RegU8` and `MaskT` from the arguments.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `in` | `RegCalc&` | Input and output register. Active elements change in place. |
| `scaleReprocal` | `RegICT&` | Bit pattern of the reciprocal scale. Interpret as `CalcType` for multiplication. |
| `maxEle` | `RegICT&` | The FP32 E2M1 path uses this register in a bitwise AND with the input to extract exponent bits. |
| `out` | `RegU8&` | Register holding packed low-precision output bytes. |
| `mask` | `MaskT` | Mask selecting active lanes. |

### Constraints

`scaleReprocal` holds the reciprocal bits. Use `RegTensor<uint8_t>` for `out`. The FP32 path calls [`CalcElementInner`](#calcelementinner) and converts through BF16. Copy `in` first if needed later.

### Example

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// Pack BF16 data x into FP8 using reciprocal scale bits and a mask in vector code.
using Traits = mx::MxQuantTraits<bfloat16_t>;
AscendC::MicroAPI::RegTensor<uint16_t> expMask;
AscendC::MicroAPI::Duplicate(expMask, Traits::EXP_MASK);
AscendC::MicroAPI::RegTensor<uint8_t> packed;
mx::CalcElementQuant<AscendC::RoundMode::CAST_RINT, float8_e4m3_t,
                     Traits::CalcType, Traits::IntCalcType>(
    x, reciprocalBits, expMask, packed, mask);
```

Depends on [epilogue policies](../dispatch_policy.md)

Referenced by [MX group quantization](../../comm/block/comm_block_mx_quant.md)
