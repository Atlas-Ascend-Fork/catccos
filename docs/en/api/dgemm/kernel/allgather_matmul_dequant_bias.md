# AllGather MatMul Dequant Bias

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_dequant_bias.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul Dequant Bias kernel targets dense models on Atlas A2 / Atlas A3. It gathers A across ranks, multiplies it by local B, and applies bias and dequantization scales to produce C.

## Class Template Overview

[`AllGatherDequantMatmulBias`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L178) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadSchedulerForAllgather_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllGatherDequantMatmulBias {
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
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockMmadSchedulerForAllgather_` | `class` | Partitions the gathered matrix into blocks and assigns multiplication tasks to compute cores. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L131) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L115)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrScale` | `GM_ADDR` | Array of N weight dequantization scales indexed by output column. |
| `ptrBias` | `GM_ADDR` | Array of N bias values indexed by output column. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_dequant_bias.hpp#L62)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `ptrA`, `ptrB`, `ptrC`, `ptrScale`, `ptrBias`, `ptrSymmetric`, and `commInterval`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutB` | Layout of result matrix C. The field is declared as `LayoutB` and initialized from `LayoutC`. The two types must be compatible. |
| `layoutScale` | `LayoutScale` | Shape and strides of the dequantization scales for computing block offsets. |
| `layoutBias` | `LayoutBias` | Shape and strides of the bias for computing block offsets. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Apply the bias and scale for each column to that column's result.
using Kernel = Catccos::DGemm::Kernel::AllGatherDequantMatmulBias<
    BlockMmad, BlockComm, BlockSchedulerForAllgather, CommBlockScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h#L96)

**Direct dependencies** · [Double-Buffered Matrix Multiplication with Bias](../block/block_mmad_pingpong_bias_fixpipe.md)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- Both `ptrBias` and `ptrScale` are indexed by output column and must cover all N columns.
