# MX AllToAllV Grouped MatMul

[简体中文](../../../../zh/api/dgemm/kernel/mx_alltoallv_group_matmul.md)

> [Source](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MX AllToAllV Grouped MatMul kernel targets MoE models on Ascend 950PR&950DT series products. It exchanges quantized inputs and their MX scales according to the token distribution across experts, then performs grouped matrix multiplication with the local expert weights.

## Class Template Overview

[`MxAllToAllVGroupedMatmulTla`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L29) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L221) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class ProblemShape_, class BlockMmad_, class BlockComm_, class BlockScaleComm_, class BlockMmadScheduler_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class MxAllToAllVGroupedMatmulTla {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `ProblemShape_` | `class` | Describes the grouped matrix multiplication dimensions, expert distribution, and token counts per rank. |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockScaleComm_` | `class` | Transfers the MX scales corresponding to the data grouped by expert. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L151) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L132)

| Field | Type and Default | Description |
| --- | --- | --- |
| `gemmShape` | `Catlass::GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Local matrix multiplication dimensions M, N, and K. Expert grouping information is supplied separately. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `epSize` | `uint32_t` | Number of ranks in the expert parallel group. Together with the total expert count, it determines the number of experts per rank. |
| `expertNum` | `uint32_t` | Total number of experts in the expert parallel group. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Results for local experts, grouped by local expert and ordered by source rank within each group. |
| `ptrMxScaleA` | `GM_ADDR` | Address of the MX group scales for the left operand A. |
| `ptrMxScaleB` | `GM_ADDR` | Address of the MX group scales for weight matrix B. |
| `ptrLocalTokensPerExpert` | `GM_ADDR` | Number of tokens sent by the local rank to each global expert, ordered by expert ID. Determines the row offsets of input shards. |
| `ptrGlobalTokensPerLocalExpert` | `GM_ADDR` | Token counts received by local experts from each source. The first dimension indexes source ranks and the second indexes local experts. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L68)

Fields with matching names and types have the same meaning as in the table above. These include `commInterval` and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | Grouped problem constructed from the matrix shape, rank index, expert count, and table of token counts per rank. |
| `scaleProblemShape` | `ProblemShape` | Scale shapes and grouping information for the expert data shards. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Results for local experts, grouped by local expert and ordered by source rank within each group. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | Address of the MX group scales for the left operand A. |
| `layoutMxScaleA` | `LayoutMxScaleA` | Shape and strides of the MX scales of A for computing block offsets. |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | Address of the MX group scales for weight matrix B. |
| `layoutMxScaleB` | `LayoutMxScaleB` | Shape and strides of the MX scales of B for computing block offsets. |
| `tagA` | `LayoutTagA` | Layout tag for matrix A used to construct tensor views and locate shards. |
| `tagB` | `LayoutTagB` | Layout tag for matrix B used to construct tensor views and locate shards. |
| `tagMxScaleA` | `LayoutTagMxScaleA` | Layout tag for the MX scales of A used to construct tensor views and locate shards. |
| `syncMmadFinish` | `GM_ADDR` | Flag buffer recording matrix multiplication progress to coordinate computation and communication. |
| `syncCommFinish` | `GM_ADDR` | Flag buffer recording communication progress so that waiting cores can check whether the current data block is ready. |
| `syncScaleMmadFinish` | `GM_ADDR` | Flag buffer recording computation progress for the scales. |
| `syncScaleCommFinish` | `GM_ADDR` | Flag buffer recording communication progress for the scales. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `blockScaleCommParams` | `BlockScaleCommParams` | Communication block settings for transferring MX scales. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Gather tokens and scales using the same expert routing and compute grouped products.
using Kernel = Catccos::DGemm::Kernel::MxAllToAllVGroupedMatmulTla<
    ProblemShape, BlockMmad, BlockCommAllGather, BlockCommAllGatherScale, BlockMmadScheduler,
    BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h#L100)
- [`ascend950_fp8_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp8_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/ascend950_fp8_mx_alltoallv_grouped_matmul_device.h#L100)

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `epSize` must be positive and divide `expertNum` evenly. The local send counts must agree with the corresponding receive counts for tokens sent by all ranks to local experts.
- Both `ptrMxScaleA` and `ptrMxScaleB` must be valid. Store one scale per 32 elements along K in each matrix's MX layout.
- Reserve separate transfer buffers and synchronization flags in symmetric memory for data and scales.
