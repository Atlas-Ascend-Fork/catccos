# BlockQuantizeBf16Fp8 / BlockQuantizeBf16Int8

[简体中文](../../../../zh/api/comm/block/block_quantize.md)

> [Source](../../../../../include/catccos/comm/block/block_quantize.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Quantizes rows at the block level for Dispatch on Ascend 950PR&950DT series products.

**Operators** Dispatch · **Model** MoE

Each core starts at the row matching its ID and advances by the number of participating cores. The function returns immediately if `CanImplement(hidden)` is false or the core count is zero. Synchronize cores before other cores read the output.

**Inheritance** `BlockQuantizeBf16Fp8` and `BlockQuantizeBf16Int8` are independent non-template classes. In both, `ArchTag` aliases `Catlass::Arch::Ascend950`. Neither has an explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`BlockQuantizeBf16Fp8::PaddedHidden`](#blockquantizebf16fp8paddedhidden) | Rounds `hidden` up to a multiple of 128 elements and returns the UB row width. |
| [`BlockQuantizeBf16Fp8::CanImplement`](#blockquantizebf16fp8canimplement) | Checks that the row width is positive and the padded workspace fits in UB. |
| [`BlockQuantizeBf16Fp8::operator()`](#blockquantizebf16fp8operator) | Quantizes BF16 input by row and writes quantized values and per-row scales. |
| [`BlockQuantizeBf16Int8::PaddedHidden`](#blockquantizebf16int8paddedhidden) | Rounds `hidden` up to a multiple of 128 elements and returns the UB row width. |
| [`BlockQuantizeBf16Int8::CanImplement`](#blockquantizebf16int8canimplement) | Checks that the row width is positive and the padded workspace fits in UB. |
| [`BlockQuantizeBf16Int8::operator()`](#blockquantizebf16int8operator) | Quantizes BF16 input by row and writes quantized values and per-row scales. |

## API Reference

### `BlockQuantizeBf16Fp8::PaddedHidden`

**Source** [`block_quantize.hpp` L27](../../../../../include/catccos/comm/block/block_quantize.hpp#L27) · `Catccos::Comm::Block`

### Description

Rounds `hidden` up to a multiple of 128 elements and returns the UB row width.

### Declaration

```cpp
static uint32_t PaddedHidden(uint32_t hidden);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `hidden` | `uint32_t` | Valid feature count per token. |

### Constraints

`hidden` counts elements. Only UB allocation uses the rounded width. GM retains the actual column count.

### Example

```cpp
// Round 130 columns up to 256.
auto padded = BlockQuantizeBf16Fp8::PaddedHidden(130);
```

### `BlockQuantizeBf16Fp8::CanImplement`

**Source** [`block_quantize.hpp` L33](../../../../../include/catccos/comm/block/block_quantize.hpp#L33) · `Catccos::Comm::Block`

### Description

Checks that the row width is positive and the padded workspace fits in UB.

### Declaration

```cpp
static bool CanImplement(uint32_t hidden);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `hidden` | `uint32_t` | Valid feature count per token. |

### Constraints

`hidden` must be positive and satisfy `2048 + 3 × PaddedHidden(hidden) + 32 ≤ UB_SIZE` after padding.

### Example

```cpp
// Check the UB capacity for one row before launching quantization.
bool fits = BlockQuantizeBf16Fp8::CanImplement(hidden);
```

### `BlockQuantizeBf16Fp8::operator()`

**Source** [`block_quantize.hpp` L40](../../../../../include/catccos/comm/block/block_quantize.hpp#L40) · `Catccos::Comm::Block`

### Description

Quantizes BF16 tokens to FP8 E4M3FN by row and writes an FP32 scale for each row.

### Declaration

```cpp
void operator()(
    Catlass::Arch::Resource<ArchTag>& resource, GM_ADDR input, GM_ADDR output, GM_ADDR scales, uint32_t rows,
    uint32_t hidden, uint32_t aicoreIdx, uint32_t aicoreNum) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `input` | `GM_ADDR` | Row-major BF16 input of shape `[rows, hidden]`. |
| `output` | `GM_ADDR` | Row-major FP8 E4M3FN output with the same shape as the input. |
| `scales` | `GM_ADDR` | FP32 dequantization vector of length `rows`. For each row, quantized value × `scale` approximates the input. |
| `rows` | `uint32_t` | Valid rows to process. |
| `hidden` | `uint32_t` | Valid feature count per token. |
| `aicoreIdx` | `uint32_t` | Zero-based logical ID of a participating core. |
| `aicoreNum` | `uint32_t` | Number of participating logical cores, used as the loop stride. |

### Constraints

`CanImplement(hidden)` must succeed and `aicoreIdx < aicoreNum` must hold. Cores process interleaved rows. Synchronize before other cores read the results.

### Example

```cpp
// Each AIV core quantizes its assigned tokens before Dispatch packs them.
BlockQuantizeBf16Fp8 quantize;
quantize(resource, input, output, scales, rows, hidden, aicoreIdx, aicoreNum);
```

### `BlockQuantizeBf16Int8::PaddedHidden`

**Source** [`block_quantize.hpp` L108](../../../../../include/catccos/comm/block/block_quantize.hpp#L108) · `Catccos::Comm::Block`

### Description

Rounds `hidden` up to a multiple of 128 elements and returns the UB row width.

### Declaration

```cpp
static uint32_t PaddedHidden(uint32_t hidden);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `hidden` | `uint32_t` | Valid feature count per token. |

### Constraints

`hidden` counts elements. Only UB allocation uses the rounded width. GM retains the actual column count.

### Example

```cpp
// Round 130 columns up to 256.
auto padded = BlockQuantizeBf16Int8::PaddedHidden(130);
```

### `BlockQuantizeBf16Int8::CanImplement`

**Source** [`block_quantize.hpp` L114](../../../../../include/catccos/comm/block/block_quantize.hpp#L114) · `Catccos::Comm::Block`

### Description

Checks that the row width is positive and the padded workspace fits in UB.

### Declaration

```cpp
static bool CanImplement(uint32_t hidden);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `hidden` | `uint32_t` | Valid feature count per token. |

### Constraints

`hidden` must be positive and satisfy `2048 + 11 × PaddedHidden(hidden) + 32 ≤ UB_SIZE` after padding.

### Example

```cpp
// Check the UB capacity for one row before launching quantization.
bool fits = BlockQuantizeBf16Int8::CanImplement(hidden);
```

### `BlockQuantizeBf16Int8::operator()`

**Source** [`block_quantize.hpp` L122](../../../../../include/catccos/comm/block/block_quantize.hpp#L122) · `Catccos::Comm::Block`

### Description

Quantizes BF16 tokens to INT8 by row and writes an FP32 scale for each row.

### Declaration

```cpp
void operator()(
    Catlass::Arch::Resource<ArchTag>& resource, GM_ADDR input, GM_ADDR output, GM_ADDR scales, uint32_t rows,
    uint32_t hidden, uint32_t aivIdx, uint32_t aivNum) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `input` | `GM_ADDR` | Row-major BF16 input of shape `[rows, hidden]`. |
| `output` | `GM_ADDR` | Row-major INT8 output with the same shape as the input. |
| `scales` | `GM_ADDR` | FP32 dequantization vector of length `rows`. For each row, quantized value × `scale` approximates the input. |
| `rows` | `uint32_t` | Valid rows to process. |
| `hidden` | `uint32_t` | Valid feature count per token. |
| `aivIdx` | `uint32_t` | Zero-based logical ID of a participating core. |
| `aivNum` | `uint32_t` | Number of participating logical cores, used as the loop stride. |

### Constraints

`CanImplement(hidden)` must succeed and `aivIdx < aivNum` must hold. Cores process interleaved rows. Synchronize before other cores read the results.

### Example

```cpp
// Each AIV core quantizes its assigned tokens before Dispatch packs them.
BlockQuantizeBf16Int8 quantize;
quantize(resource, input, output, scales, rows, hidden, aivIdx, aivNum);
```

## Examples and Source Code

- [`ascend950_dispatch`](../../../../../examples/ascend950_dispatch/README_en.md) · [`ascend950_dispatch_host.h`](../../../../../examples/ascend950_dispatch/ascend950_dispatch_host.h)
