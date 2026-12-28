# BiasFixpipeBlockMmad

[简体中文](../../../../zh/api/dgemm/block/block_mmad_pingpong_bias_fixpipe.md)

> [Source](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template for double-buffered MatMul with bias and result writeback.

**Operators** MatMul with bias and dequantization · **Model** General

**Inheritance** `BiasFixpipeBlockMmad` is a struct template with no explicit base class. Template parameters combine matrix types, bias, and partitioning policy.

## API Index

| API | Description |
| --- | --- |
| [`BiasFixpipeBlockMmad`](#biasfixpipeblockmmad) | Allocates core buffers for A, B, bias, and per-channel scales and initializes pipeline events. |
| [`BiasFixpipeBlockMmad::operator()`](#biasfixpipeblockmmadoperator) | Adds bias during double-buffered MatMul and writes back through Fixpipe. |

## Template Parameters

### [`BiasFixpipeBlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp#L29)

```cpp
template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_>
struct BiasFixpipeBlockMmad;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | Policy type selecting the architecture, pipeline depth, and specialization. |
| `L1TileShape_` | `class` | `[M, N, K]` of a MatMul tile in L1. |
| `L0TileShape_` | `class` | `[M, N, K]` of one multiply-accumulate tile in L0. |
| `AType_` | `class` | Type of left matrix A. |
| `BType_` | `class` | Type of right matrix B. |
| `CType_` | `class` | Element type and layout of output C. Requires `Catlass::layout::RowMajor`. |
| `BiasType_` | `class` | Bias vector type providing `Element` and `Layout`. |

## API Reference

### `BiasFixpipeBlockMmad`

**Source** [`block_mmad_pingpong_bias_fixpipe.hpp` L111](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp#L111)

### Description

Allocates core buffers for A, B, bias, and per-channel scales and initializes pipeline events.

### Declaration

```cpp
CATLASS_DEVICE BiasFixpipeBlockMmad(
    Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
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
// Initialize core resources with the device-selected BiasFixpipeBlockMmad type before the compute loop.
BlockMmad blockMmad(resource);
```

### `BiasFixpipeBlockMmad::operator()`

**Source** [`block_mmad_pingpong_bias_fixpipe.hpp` L161](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp#L161)

### Description

Adds bias during double-buffered MatMul and writes back through Fixpipe.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementScale> const& gmBlockS,
    Catlass::layout::VectorLayout const& layoutScale,
    AscendC::GlobalTensor<ElementBias> const& gmBias, GemmCoord const& actualShape);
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
| `gmBlockS` | `AscendC::GlobalTensor<ElementScale> const&` | Per-output-channel dequantization scales in GM. |
| `layoutScale` | `Catlass::layout::VectorLayout const&` | Scale vector layout. Reads scales for the current block's valid output columns. |
| `gmBias` | `AscendC::GlobalTensor<ElementBias> const&` | Bias added per output column. |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |

### Constraints

Output C must be row-major. The scale vector and bias must cover all valid output columns in this block.

### Example

```cpp
// Multiply and accumulate with bias using the actual shape.
blockMmad(
    gmA, layoutA, gmB, layoutB, gmC, layoutC, gmBlockS, layoutScale, gmBias, actualShape);
```

Referenced by · [AllGather MatMul Dequant Bias](../kernel/allgather_matmul_dequant_bias.md)
