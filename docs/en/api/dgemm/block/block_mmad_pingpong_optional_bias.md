# BlockMmad (Optional Bias)

[简体中文](../../../../zh/api/dgemm/block/block_mmad_pingpong_optional_bias.md)

> [Source](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Performs block multiply-accumulate with optional bias for MatMul Dequant ReduceScatter Write on Atlas A2 and Atlas A3.

**Operators** MatMul Dequant ReduceScatter · **Model** Dense

**Inheritance** Partial specialization of `Catlass::Gemm::Block::BlockMmad` for `Catccos::Gemm::MmadAtlasA2PingpongOptionalBias`. No explicit base class. The policy itself inherits `Catlass::Gemm::MmadAtlasA2`.

## API Index

| API | Description |
| --- | --- |
| [`BlockMmad`](#blockmmad) | Initializes core buffers and pipeline events for A, B, and optional bias. |
| [`BlockMmad::operator()`](#blockmmadoperator) | Performs MatMul. When `gmBias.GetPhyAddr()` is non-null, adds bias per column during accumulator initialization. |

## Template Parameters

### [`BlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp#L27)

```cpp
template <
    bool ENABLE_UNIT_FLAG_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_, class TileCopy_, class TileMmad_>
struct BlockMmad<
    Catccos::Gemm::MmadAtlasA2PingpongOptionalBias<ENABLE_UNIT_FLAG_>, L1TileShape_, L0TileShape_, AType_, BType_,
    CType_, BiasType_, TileCopy_, TileMmad_>;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ENABLE_UNIT_FLAG_` | `bool` | Whether hardware flags coordinate MatMul and writeback. |
| `L1TileShape_` | `class` | `[M, N, K]` of a MatMul tile in L1. |
| `L0TileShape_` | `class` | `[M, N, K]` of one multiply-accumulate tile in L0. |
| `AType_` | `class` | Type of left matrix A. |
| `BType_` | `class` | Type of right matrix B. |
| `CType_` | `class` | Element type and layout of output C. Requires `Catlass::layout::RowMajor`. |
| `BiasType_` | `class` | Bias vector type providing `Element` and `Layout`. |
| `TileCopy_` | `class` | Copy implementation for one compute block. Specifies the memory levels used by inputs and results. |
| `TileMmad_` | `class` | Tile template performing one matrix multiply-accumulate. |

## API Reference

### `BlockMmad`

**Source** [`block_mmad_pingpong_optional_bias.hpp` L104](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp#L104)

### Description

Initializes core buffers and pipeline events for A, B, and optional bias.

### Declaration

```cpp
CATLASS_DEVICE BlockMmad(Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `l1BufAddrStart` | `uint32_t = 0` | Starting byte offset in this core's L1 buffer. |

### Constraints

The compute block uses this core's `resource`. Buffers at each level must accommodate the configured tile sizes and pipeline stages.

### Example

```cpp
// Initialize core resources with the device-selected BlockMmad type before the compute loop.
BlockMmad blockMmad(resource);
```

### `BlockMmad::operator()`

**Source** [`block_mmad_pingpong_optional_bias.hpp` L157](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp#L157)

### Description

Performs MatMul. When `gmBias.GetPhyAddr()` is non-null, adds bias per column during accumulator initialization.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementBias> const& gmBias, Catlass::GemmCoord const& actualShape);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmA` | `AscendC::GlobalTensor<ElementA> const&` | Current input block of left matrix A. |
| `layoutA` | `LayoutA const&` | Layout of A used to locate the current M and K subblock. |
| `gmB` | `AscendC::GlobalTensor<ElementB> const&` | Current input block of right matrix B. |
| `layoutB` | `LayoutB const&` | Layout of B used to locate the current K and N subblock. |
| `gmC` | `AscendC::GlobalTensor<ElementC> const&` | Starting GM write address for the current result block C. |
| `layoutC` | `LayoutC const&` | Row-major layout of C providing the writeback stride. |
| `gmBias` | `AscendC::GlobalTensor<ElementBias> const&` | Bias vector by output column. A physical address of `nullptr` skips bias addition. |
| `actualShape` | `Catlass::GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |

### Constraints

C must be row-major. Bias elements cannot use `bfloat16_t`. Valid blocks must fit the configured block shape.

### Example

```cpp
// Multiply and accumulate with bias using the actual shape.
blockMmad(gmA, layoutA, gmB, layoutB, gmC, layoutC, gmBias, actualShape);
```

## Examples and Source Code

- [`matmul_dequant_reduce_scatter_write`](../../../../../examples/matmul_dequant_reduce_scatter_write/README_en.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)

Direct dependencies · [Optional bias policy](../dispatch_policy.md)
