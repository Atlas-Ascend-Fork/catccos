# Epilogue Dispatch Policies

[简体中文](../../../zh/api/epilogue/dispatch_policy.md)

> [Source](../../../../include/catccos/epilogue/dispatch_policy.hpp) · [Block APIs](block/README.md) · [CATCCOS API List](../README.md)

## Overview

Select an epilogue for quantization, dequantization or SwiGLU.

**Operators** Quant AllGather and expert matrix multiplication · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`EpilogueAtlasA2PerTokenDequantSwiglu`](#epilogueatlasa2pertokendequantswiglu) | Select SwiGLU on Atlas A2 with optional per-token dequantization. |
| [`EpilogueAscend950RegBaseSwiglu`](#epilogueascend950regbaseswiglu) | Configure register-based SwiGLU tiles on Ascend 950. |
| [`EpilogueAtlasA5PerTensorQuant`](#epilogueatlasa5pertensorquant) | Select per-tensor quantization on Ascend 950. |
| [`EpilogueAtlasA2PerTokenDequantWithDst`](#epilogueatlasa2pertokendequantwithdst) | Select per-token dequantization with a destination tensor on Atlas A2. |

## `EpilogueAtlasA2PerTokenDequantSwiglu`

**Source** [`dispatch_policy.hpp` L19](../../../../include/catccos/epilogue/dispatch_policy.hpp#L19) · Policy struct · `Catccos::Epilogue`

### Description

Select SwiGLU on Atlas A2 with optional per-token dequantization.

**Inheritance** Policy template with no explicit base.

### Declaration

```cpp
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequantSwiglu {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB buffer stages. This SwiGLU implementation supports up to two. |

**Types and constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | Select the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Specify the number of UB stages. |

### Output Provide ArchTag and UB_STAGES in a compile-time policy type

### Constraints

The dequantized result must split equally into gate and value branches.

### Example

```cpp
// Dequantize per token and apply activation after expert computation.
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<2>;
```

## `EpilogueAscend950RegBaseSwiglu`

**Source** [`dispatch_policy.hpp` L25](../../../../include/catccos/epilogue/dispatch_policy.hpp#L25) · Policy struct · `Catccos::Epilogue`

### Description

Configure register-based SwiGLU tiles on Ascend 950.

**Inheritance** Policy template with no explicit base.

### Declaration

```cpp
template <uint32_t UB_STAGES_, uint32_t TILE_M_ = 1>
struct EpilogueAscend950RegBaseSwiglu {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t TILE_M = TILE_M_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB buffer stages. Register-based SwiGLU supports one or two. |
| `TILE_M_` | `uint32_t`, default 1 | Rows per tile. Must be positive. |

**Types and constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | Select the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Specify the number of UB stages. |
| `TILE_M` | `TILE_M_` | Specify the rows processed per block. |

### Output Provide ArchTag, UB_STAGES and TILE_M in a compile-time policy type

### Constraints

`TILE_M_` must be positive. The buffers must fit both inputs for the current block of rows.

### Example

```cpp
// Configure the rows per iteration for expert activation.
using Policy = Catccos::Epilogue::EpilogueAscend950RegBaseSwiglu<2, 1>;
```

## `EpilogueAtlasA5PerTensorQuant`

**Source** [`dispatch_policy.hpp` L32](../../../../include/catccos/epilogue/dispatch_policy.hpp#L32) · Policy struct · `Catccos::Epilogue`

### Description

Select per-tensor quantization on Ascend 950.

**Inheritance** Policy template with no explicit base.

### Declaration

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct EpilogueAtlasA5PerTensorQuant {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IsDynamic = IsDynamic_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of rotating UB stages. Storage depends on the stage count and the space per stage. |
| `IsDynamic_` | `bool`, default `false` | Compile-time quantization flag. The implementation takes the processing length from `actualBlockShape`. |

**Types and constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | Select the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Specify the number of UB stages. |
| `IsDynamic` | `IsDynamic_` | Store the value of `IsDynamic_`. |

### Output Provide ArchTag, UB_STAGES and IsDynamic in a compile-time policy type

### Constraints

All elements in the tensor use one scale.

### Example

**Quant AllGather** · An AIV quantizes local input before gathering

Reuse one scale for all input blocks. Transfer the quantized output across ranks. The communication block reads the quantized type.

```cpp
// Use two UB stages and specify the actual block size at runtime.
using Policy = Catccos::Epilogue::EpilogueAtlasA5PerTensorQuant<2, true>;
using BlockQuant = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, InputType, OutputType, ElementScale, TileSchedulerForQuant>;

// Quantize before communication. Both send and receive blocks use the quantized data type.
using RemoteSrcType = OutputType;
using RemoteDstType = OutputType;
```

**Source locations** [Quantization block configuration at L86](../../../../examples/ascend950_quant_allgather/quant_allgather_device.h#L86) · [Quantization call at L218](../../../../include/catccos/comm/kernel/quant_allgather.hpp#L218)

## `EpilogueAtlasA2PerTokenDequantWithDst`

**Source** [`dispatch_policy.hpp` L39](../../../../include/catccos/epilogue/dispatch_policy.hpp#L39) · Policy struct · `Catccos::Epilogue`

### Description

Select per-token dequantization with a destination tensor on Atlas A2.

**Inheritance** Policy template with no explicit base.

### Declaration

```cpp
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequantWithDst {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of rotating UB stages. Storage depends on the stage count and the space per stage. |

**Types and constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | Select the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Specify the number of UB stages. |

### Output Provide ArchTag and UB_STAGES in a compile-time policy type

### Constraints

Provide one scale per valid row and allocate the destination.

### Example

```cpp
// Write per-token dequantized results to the destination tensor.
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantWithDst<2>;
```

## Examples and Source Code

- [`matmul_dequant_reduce_scatter_write`](../../../../examples/matmul_dequant_reduce_scatter_write/README_en.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)
