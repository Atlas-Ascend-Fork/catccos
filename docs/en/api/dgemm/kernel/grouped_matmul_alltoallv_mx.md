# MX Grouped MatMul AllToAllV

[简体中文](../../../../zh/api/dgemm/kernel/grouped_matmul_alltoallv_mx.md)

> [Source](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_mx.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MX Grouped MatMul AllToAllV kernel targets MoE models on Ascend 950PR&950DT series products. It performs grouped matrix multiplication by local expert using MX inputs and their scales, then returns the results according to the token distribution.

## Class Template Overview

[`GroupedMatmulAllToAllVMx`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_mx.hpp#L27) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_mx.hpp#L188) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class ProblemShape_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class GroupedMatmulAllToAllVMx {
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
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_mx.hpp#L140) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_mx.hpp#L120)

| Field | Type and Default | Description |
| --- | --- | --- |
| `gemmShape` | `Catlass::GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Local matrix multiplication dimensions M, N, and K. Expert grouping information is supplied separately. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of blocks assigned to each compute core per round. Multiply by the number of participating cores to obtain the total compute block count per round. |
| `epSize` | `uint32_t` | Number of ranks in the expert parallel group. Together with the total expert count, it determines the number of experts per rank. |
| `expertNum` | `uint32_t` | Total number of experts in the expert parallel group. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrMxScaleA` | `GM_ADDR` | Address of the MX group scales for the left operand A. |
| `ptrMxScaleB` | `GM_ADDR` | Address of the MX group scales for weight matrix B. |
| `ptrC` | `GM_ADDR` | Receives grouped matrix multiplication results from all sources in global expert ID order. Local receive counts determine the valid row count. |
| `ptrLocalTokensPerExpert` | `GM_ADDR` | Token counts received by the local rank from each global expert in expert ID order. Determines the row offsets of received shards. |
| `ptrGlobalTokensPerLocalExpert` | `GM_ADDR` | Token counts sent by each local expert to each destination. The first dimension indexes destination ranks and the second indexes local experts. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_mx.hpp#L67)

Fields with matching names and types have the same meaning as in the table above. These include `commInterval` and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | Grouped problem constructed from the matrix shape, rank index, expert count, and table of token counts per rank. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | Address of the MX group scales for the left operand A. |
| `layoutMxScaleA` | `LayoutMxScaleA` | Shape and strides of the MX scales of A for computing block offsets. |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | Address of the MX group scales for weight matrix B. |
| `layoutMxScaleB` | `LayoutMxScaleB` | Shape and strides of the MX scales of B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Receives grouped matrix multiplication results from all sources in global expert ID order. Local receive counts determine the valid row count. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutTagComm` | `LayoutTagComm` | Layout tag for the communication buffer used to construct tensor views and locate shards. |
| `syncMmadFinish` | `GM_ADDR` | Flag buffer recording matrix multiplication progress to coordinate computation and communication. |
| `syncCommFinish` | `GM_ADDR` | Flag buffer recording communication progress so that waiting cores can check whether the current data block is ready. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | Block and core partitioning settings for the communication scheduler to compute the rank and coordinates of the current task. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Use each expert's MX weights and scales and return results according to routing.
using Kernel = Catccos::DGemm::Kernel::GroupedMatmulAllToAllVMx<
    ProblemShape, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_fp4_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README_en.md) · [`ascend950_fp4_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/ascend950_fp4_mx_grouped_matmul_alltoallv_device.h#L86)
- [`ascend950_fp8_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README_en.md) · [`ascend950_fp8_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/ascend950_fp8_mx_grouped_matmul_alltoallv_device.h#L86)

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `epSize` must be positive and divide `expertNum` evenly. The local send counts must agree with the corresponding receive counts for tokens sent by all ranks to local experts.
- Both `ptrMxScaleA` and `ptrMxScaleB` must be valid. Store one scale per 32 elements along K in each matrix's MX layout.
