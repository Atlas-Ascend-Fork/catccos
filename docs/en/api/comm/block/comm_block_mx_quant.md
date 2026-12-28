# CommBlockMxQuant

[简体中文](../../../../zh/api/comm/block/comm_block_mx_quant.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template for MX group quantization and scale generation.

**Operators** MX Quant AllGather · **Model** General

**Inheritance** `CommBlockMxQuant` is a class template. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`CommBlockMxQuant`](#commblockmxquant) | Partitions UB for input, quantized output, and scales based on the column count. |
| [`InitBlockLoop`](#initblockloop) | Initializes synchronization events for transfers before the block loop. |
| [`FinalizeBlockLoop`](#finalizeblockloop) | Finishes the block loop so subsequent operations can reuse core resources. |
| [`CommBlockMxQuant::operator()`](#commblockmxquantoperator) | Quantizes the input block in groups and writes quantized values and shared exponents separately. |
| [`QuantFromUb`](#quantfromub) | Reads ready input from UB and writes MX data and scales. |
| [`QuantFromUb2D`](#quantfromub2d) | Quantizes UB data in 2D blocks and writes data and scales separately. |
| [`QuantScatterPacked`](#quantscatterpacked) | Writes quantized results to the packing region using expanded row indices. |

## Template Parameters

```cpp
template <uint32_t UB_STAGES_, uint32_t BLOCK_SIZE_, int64_t ROUND_MODE_, class CType_, class DType_>
class CommBlockMxQuant;
```

### [`CommBlockMxQuant`](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L42)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of reusable UB buffer slots. |
| `BLOCK_SIZE_` | `uint32_t` | Number of elements sharing one scale. |
| `ROUND_MODE_` | `int64_t` | Rounding mode for conversion to the target floating-point precision. |
| `CType_` | `class` | Element type and layout of the quantization input. |
| `DType_` | `class` | Element type and layout of the quantized output. |

## Runtime Parameters

### [`Params`](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L83)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `N` | `uint32_t = 0` | Column count of the matrix to quantize. |

## API Reference

### `CommBlockMxQuant`

**Source** [`comm_block_mx_quant.hpp` L91](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L91) · `Catccos::Comm::Block`

### Description

Partitions UB for input, quantized output, and scales based on the column count.

### Declaration

```cpp
CommBlockMxQuant(Catlass::Arch::Resource<ArchTag>& resource, Params const& params = Params{});
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `params` | `Params const& = Params{}` | Configuration for this specialization. See Runtime Parameters for the fields. |

### Constraints

For quantization, `N` must be positive and divisible by `BLOCK_SIZE_`. Input, output, and workspace must each fit one row.

### Example

```cpp
// Allocate quantization and scale buffers based on columns per token.
typename BlockMxQuant::Params params{n};
BlockMxQuant quant(resource, params);
```

### `InitBlockLoop`

**Source** [`comm_block_mx_quant.hpp` L131](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L131) · `Catccos::Comm::Block`

### Description

Initializes synchronization events for transfers before the block loop.

### Declaration

```cpp
void InitBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

Call once before quantization to set up Vector and MTE handshake events for each stage.

### Example

```cpp
// Enable reads and writes for each stage before quantizing the first block.
quant.InitBlockLoop();
```

### `FinalizeBlockLoop`

**Source** [`comm_block_mx_quant.hpp` L146](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L146) · `Catccos::Comm::Block`

### Description

Finishes the block loop so subsequent operations can reuse core resources.

### Declaration

```cpp
void FinalizeBlockLoop();
```

### Parameters

No explicit parameters.

### Constraints

Call after submitting all blocks. This waits only for local stage events. Synchronize ranks separately.

### Example

```cpp
// After the final writeback, check that all UB slots are available again.
quant.FinalizeBlockLoop();
```

### `CommBlockMxQuant::operator()`

**Source** [`comm_block_mx_quant.hpp` L155](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L155) · `Catccos::Comm::Block`

### Description

Quantizes the input block in groups and writes quantized values and shared exponents separately.

### Declaration

```cpp
void operator()(
    AscendC::GlobalTensor<ElementC> const& gmInput, LayoutC const& layoutInput,
    AscendC::GlobalTensor<ElementD> const& gmQuantOut, LayoutD const& layoutQuantOut,
    AscendC::GlobalTensor<ElementScale> const& gmScaleOut, LayoutD const& layoutScaleOut,
    Catlass::MatrixCoord const& actualBlockShape);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmInput` | `AscendC::GlobalTensor<ElementC> const&` | Start of the current block in the input tensor. |
| `layoutInput` | `LayoutC const&` | Logical shape and strides of the matrix used to compute block addresses. |
| `gmQuantOut` | `AscendC::GlobalTensor<ElementD> const&` | Write address for quantized data in GM. |
| `layoutQuantOut` | `LayoutD const&` | Quantized data layout used to locate the start of each output row. |
| `gmScaleOut` | `AscendC::GlobalTensor<ElementScale> const&` | GM write address for the E8M0 scale shared by each group. |
| `layoutScaleOut` | `LayoutD const&` | Scale layout used to locate the start of each output row. |
| `actualBlockShape` | `Catlass::MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |

### Constraints

Processes `N` columns per row as set at construction. Writes quantized data and scales to separate tensors.

### Example

```cpp
// MX Quant AllGather generates data and scales locally first.
quant(gmInput, layoutInput, gmQuantOut, layoutQuantOut, gmScaleOut, layoutScaleOut, actualBlockShape);
```

### `QuantFromUb`

**Source** [`comm_block_mx_quant.hpp` L210](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L210) · `Catccos::Comm::Block`

### Description

Reads ready input from UB and writes MX data and scales.

### Declaration

```cpp
void QuantFromUb(
    AscendC::LocalTensor<ElementC> const& ubInput, AscendC::GlobalTensor<ElementD> const& gmQuantOut,
    LayoutD const& layoutQuantOut, AscendC::GlobalTensor<ElementScale> const& gmScaleOut,
    LayoutD const& layoutScaleOut, Catlass::MatrixCoord const& actualBlockShape);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ubInput` | `AscendC::LocalTensor<ElementC> const&` | Input already in this core's UB. |
| `gmQuantOut` | `AscendC::GlobalTensor<ElementD> const&` | Write address for quantized data in GM. |
| `layoutQuantOut` | `LayoutD const&` | Quantized data layout used to locate the start of each output row. |
| `gmScaleOut` | `AscendC::GlobalTensor<ElementScale> const&` | GM write address for the E8M0 scale shared by each group. |
| `layoutScaleOut` | `LayoutD const&` | Scale layout used to locate the start of each output row. |
| `actualBlockShape` | `Catlass::MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |

### Constraints

Quantizes tightly packed UB input row by row, with `N` elements per row.

### Example

```cpp
// Skip the GM read because the previous step populated UB.
quant.QuantFromUb(ubInput, gmQuantOut, layoutQuantOut, gmScaleOut, layoutScaleOut, actualBlockShape);
```

### `QuantFromUb2D`

**Source** [`comm_block_mx_quant.hpp` L253](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L253) · `Catccos::Comm::Block`

### Description

Quantizes UB data in 2D blocks and writes data and scales separately.

### Declaration

```cpp
void QuantFromUb2D(
    AscendC::LocalTensor<ElementC> const& ubInput, AscendC::GlobalTensor<ElementD> const& gmQuantOut,
    LayoutD const& layoutQuantOut, AscendC::GlobalTensor<ElementScale> const& gmScaleOut,
    LayoutD const& layoutScaleOut, Catlass::MatrixCoord const& actualBlockShape);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ubInput` | `AscendC::LocalTensor<ElementC> const&` | Input already in this core's UB. |
| `gmQuantOut` | `AscendC::GlobalTensor<ElementD> const&` | Write address for quantized data in GM. |
| `layoutQuantOut` | `LayoutD const&` | Quantized data layout used to locate the start of each output row. |
| `gmScaleOut` | `AscendC::GlobalTensor<ElementScale> const&` | GM write address for the E8M0 scale shared by each group. |
| `layoutScaleOut` | `LayoutD const&` | Scale layout used to locate the start of each output row. |
| `actualBlockShape` | `Catlass::MatrixCoord const&` | `[row, column]`, two `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |

### Constraints

The input block must be contiguous. Falls back to row-by-row processing for more than `tileRows` rows or more than 32 scales per row.

### Example

```cpp
// Process multiple contiguous rows and write them back with a 2D copy.
quant.QuantFromUb2D(ubInput, gmQuantOut, layoutQuantOut, gmScaleOut, layoutScaleOut, actualBlockShape);
```

### `QuantScatterPacked`

**Source** [`comm_block_mx_quant.hpp` L318](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L318) · `Catccos::Comm::Block`

### Description

Writes quantized results to the packing region using expanded row indices.

### Declaration

```cpp
void QuantScatterPacked(
    AscendC::GlobalTensor<ElementC> const& gmInput, AscendC::GlobalTensor<int32_t> const& gmExpandedRowIdx,
    AscendC::GlobalTensor<uint8_t> const& gmPackedOut, uint32_t tokenBegin, uint32_t tokenCount, uint32_t topK);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmInput` | `AscendC::GlobalTensor<ElementC> const&` | Start of the current block in the input tensor. |
| `gmExpandedRowIdx` | `AscendC::GlobalTensor<int32_t> const&` | Output row table indexed by original token row and route index. Negative destination rows skip the route. |
| `gmPackedOut` | `AscendC::GlobalTensor<uint8_t> const&` | Packed output. Each row contains quantized values followed by E8M0 scales. The row stride is 32-byte aligned. |
| `tokenBegin` | `uint32_t` | Original input row of the first token to quantize. |
| `tokenCount` | `uint32_t` | Number of tokens starting at `tokenBegin`. |
| `topK` | `uint32_t` | Number of experts selected per token. |

### Constraints

Each 32-byte-aligned destination row contains FP8 data, E8M0 scales, then padding. Negative destination row IDs are skipped.

### Example

```cpp
// Quantize each token once and scatter results to the row slots specified by the routing table.
quant.QuantScatterPacked(gmInput, gmExpandedRowIdx, gmPackedOut, tokenBegin, tokenCount, topK);
```

## Examples and Source Code

- [`ascend950_mx_quant_allgather`](../../../../../examples/ascend950_mx_quant_allgather/README_en.md) · [`mx_quant_allgather_device.h`](../../../../../examples/ascend950_mx_quant_allgather/mx_quant_allgather_device.h)

Direct dependencies · [Dynamic MX quantization utilities](../../epilogue/block/block_epilogue_dynamic_mx_quant.md)
