# MX AllGather MatMul

[简体中文](../../../../zh/api/dgemm/kernel/mx_allgather_matmul.md)

> [Source](../../../../../include/catccos/dgemm/kernel/mx_allgather_matmul.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MX AllGather MatMul kernel targets dense models on Ascend 950PR&950DT series products. It gathers A and its MX scales together, multiplies using local B and its scales, and writes C in source rank order.

## Class Template Overview

[`MxAllGatherMatmulTla`](../../../../../include/catccos/dgemm/kernel/mx_allgather_matmul.hpp#L20) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/mx_allgather_matmul.hpp#L191) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockAllGatherScale_, class BlockScheduler_,
    class BlockAllGatherScheduler_, uint32_t WORKSPACE_STAGES_>
class MxAllGatherMatmulTla {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockAllGather_` | `class` | Runs AllGather to collect data blocks by source rank. |
| `BlockAllGatherScale_` | `class` | Gathers the MX scales for A across ranks. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `BlockAllGatherScheduler_` | `class` | Selects the peers and data blocks for AllGather. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/mx_allgather_matmul.hpp#L137) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/mx_allgather_matmul.hpp#L121)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the number of rows contributed by each rank, K is the shared dimension, and N is the local output column count. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Local input A of shape `[M, K]`. Each round contributes a contiguous range of rows along M. |
| `ptrB` | `GM_ADDR` | Local weight matrix B of shape `[K, N]`. AllGather excludes B. |
| `ptrMxScaleA` | `GM_ADDR` | MX group scales for A, gathered with the corresponding row blocks of A. |
| `ptrMxScaleB` | `GM_ADDR` | MX group scales for local B. AllGather excludes these scales. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`. Row block i holds the product of A from source i and local B. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/mx_allgather_matmul.hpp#L59)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Local input A of shape `[M, K]`. Each round contributes a contiguous range of rows along M. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Local weight matrix B of shape `[K, N]`. AllGather excludes B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[RankSize × M, N]`. Row block i holds the product of A from source i and local B. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | MX group scales for A, gathered with the corresponding row blocks of A. |
| `layoutMxScaleA` | `LayoutMxScaleA` | Shape and strides of the MX scales of A for computing block offsets. |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | MX group scales for local B. AllGather excludes these scales. |
| `layoutMxScaleB` | `LayoutMxScaleB` | Shape and strides of the MX scales of B for computing block offsets. |
| `layoutTagA` | `LayoutTagA` | Layout tag for matrix A used to construct tensor views and locate shards. |
| `layoutTagMxScaleA` | `LayoutTagMxScaleA` | Layout tag for the MX scales of A used to construct tensor views and locate shards. |
| `allGatherParams` | `BlockAllGatherParams` | Transfer settings for the AllGather communication block. |
| `allGatherScaleParams` | `BlockAllGatherScaleParams` | Communication block settings for gathering MX scales. |
| `commParams` | `BlockCommParams` | Communication scheduler settings for assigning shards and choosing destination ranks. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Read A and its scales with matching source indices and compute C.
using Kernel = Catccos::DGemm::Kernel::MxAllGatherMatmulTla<
    BlockMmad, BlockCommAllGather, BlockCommAllGatherScale, BlockMmadScheduler, BlockCommScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_fp4_mx_allgather_matmul`](../../../../../examples/ascend950_fp4_mx_allgather_matmul/README_en.md) · [`ascend950_fp4_mx_allgather_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_allgather_matmul/ascend950_fp4_mx_allgather_matmul_device.h#L84)
- [`ascend950_fp8_mx_allgather_matmul`](../../../../../examples/ascend950_fp8_mx_allgather_matmul/README_en.md) · [`ascend950_fp8_mx_allgather_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_allgather_matmul/ascend950_fp8_mx_allgather_matmul_device.h#L84)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- Both `ptrMxScaleA` and `ptrMxScaleB` must be valid. Store one scale per 32 elements along K in each matrix's MX layout.
