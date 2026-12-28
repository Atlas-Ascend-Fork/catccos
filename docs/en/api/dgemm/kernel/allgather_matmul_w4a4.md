# AllGather MatMul W4A4

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_w4a4.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul W4A4 kernel targets dense models on Atlas A2 / Atlas A3. It gathers low-precision inputs from all ranks, performs 4-bit matrix multiplication, and dequantizes the accumulator C into D using per-column and per-token scales.

## Class Template Overview

[`AllGatherW4A4Matmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L29) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L166) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockEpilogue_, class BlockComm_, class BlockMmadSchedulerForAllgather_,
    class BlockSchedulerForDequantInAiv_, class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class AllGatherW4A4Matmul {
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
| `BlockEpilogue_` | `class` | Uses weight and per-token scales to dequantize the accumulated result and produce D. |
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockMmadSchedulerForAllgather_` | `class` | Partitions the gathered matrix into blocks and assigns multiplication tasks to compute cores. |
| `BlockSchedulerForDequantInAiv_` | `class` | Assigns dequantization tasks to AIV cores and locates the accumulator blocks to process. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L131) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L114)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Matrix multiplication accumulator of shape `[RankSize × M, N]`. Postprocessing dequantizes it and writes the result to D. |
| `ptrD` | `GM_ADDR` | Dequantized output D of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrScale` | `GM_ADDR` | Array of N weight dequantization scales indexed by output column. |
| `ptrPerTokenScale` | `GM_ADDR` | Array of `RankSize × M` per-token dequantization scales indexed by gathered row. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Conversion retains the supplied row count and sets the column count to the full width K of local A. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_w4a4.hpp#L60)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `ptrA`, `ptrB`, `ptrC`, `ptrD`, `ptrScale`, `ptrPerTokenScale`, `ptrSymmetric`, and `commInterval`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutC` | Layout for reading and dequantizing the matrix multiplication accumulator block by block. |
| `layoutD` | `LayoutD` | Shape and strides of output D for computing block offsets. |
| `layoutScale` | `LayoutScale` | Shape and strides of the dequantization scales for computing block offsets. |
| `layoutPerTokenScale` | `LayoutPerTokenScale` | Shape and strides of the per-token scales for computing block offsets. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Write the accumulator to C and dequantize it into D.
using Kernel = Catccos::DGemm::Kernel::AllGatherW4A4Matmul<
    BlockMmad, BlockEpilogue, BlockComm, BlockSchedulerForAllgather, BlockSchedulerForDequantInAiv,
    CommBlockScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_w4a4`](../../../../../examples/allgather_matmul_w4a4/README_en.md) · [`allgather_matmul_w4a4_device.h`](../../../../../examples/allgather_matmul_w4a4/allgather_matmul_w4a4_device.h#L127)

**Direct dependencies** · [Row-Major INT4 Copy](../../comm/tile/copy_int4_rowmajor.md)

## Constraints

- `ptrScale` must cover N columns and `ptrPerTokenScale` must cover all `RankSize × M` gathered rows.
- Allocate `[RankSize × M, N]` elements each for `ptrC` and `ptrD` using their respective element types.
