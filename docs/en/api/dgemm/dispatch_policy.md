# MmadAtlasA2PingpongOptionalBias

[简体中文](../../../zh/api/dgemm/dispatch_policy.md)

> [Source](../../../../include/catccos/dgemm/dispatch_policy.hpp) · [Block APIs](block/README.md) · [CATCCOS API List](../README.md)

## Overview

Configure double-buffered matrix multiplication and Unit Flag on Atlas A2.

**Operators** MatMul Dequant ReduceScatter · **Model** Dense

## API Index

| API | Description |
| --- | --- |
| [`MmadAtlasA2PingpongOptionalBias`](#mmadatlasa2pingpongoptionalbias) | Select a double-buffered Atlas A2 matrix multiplication policy with optional bias. |

## `MmadAtlasA2PingpongOptionalBias`

**Source** [`dispatch_policy.hpp` L23](../../../../include/catccos/dgemm/dispatch_policy.hpp#L23) · Policy struct · `Catccos::Gemm`

### Description

Select a double-buffered Atlas A2 matrix multiplication policy with optional bias.

**Inheritance** Publicly derives from `Catlass::Gemm::MmadAtlasA2` and configures double buffering and Unit Flag.

### Declaration

```cpp
template <bool ENABLE_UNIT_FLAG_ = false>
struct MmadAtlasA2PingpongOptionalBias : public Catlass::Gemm::MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `ENABLE_UNIT_FLAG_` | `bool`, default `false` | Enable Unit Flag synchronization in the matrix unit. The compute block call determines whether to use bias. |

**Types and constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `STAGES` | `2` | Use two buffer stages. |
| `ENABLE_UNIT_FLAG` | `ENABLE_UNIT_FLAG_` | Pass through the Unit Flag setting. |

### Output Provide STAGES and ENABLE_UNIT_FLAG in a compile-time policy type

### Constraints

Use only with compatible Atlas A2 compute blocks. `ENABLE_UNIT_FLAG_` controls synchronization independently of the bias address.

### Example

**MatMul Dequant ReduceScatter** · Configure AIC matrix multiplication with optional bias

The AIC checks the bias address to decide whether to add bias, then writes intermediate results for AIV dequantization and reduction.

```cpp
// false controls Unit Flag. The runtime bias address determines whether to add bias.
using Policy = Catccos::Gemm::MmadAtlasA2PingpongOptionalBias<false>;
// Pass the double-buffer policy, both tiling levels and tensor types to the matrix multiplication block.
using BlockMmad = Catlass::Gemm::Block::BlockMmad<
    Policy, L1TileShape, L0TileShape, AType, BType, CType, BiasType>;
```

**Source locations** [MatMul configuration at L54](../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L54) · [Bias and result addresses at L265](../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L265)

## Examples and Source Code

- [`matmul_dequant_reduce_scatter_write`](../../../../examples/matmul_dequant_reduce_scatter_write/README_en.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)
