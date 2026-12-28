# AllGather MatMul (Gather Output)

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_with_gather_result.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_gather_result.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Atlas A2 / Atlas A3. It gathers A by row and multiplies it by local B while retaining the gathered A for subsequent operators.

## Class Template Overview

[`AllGatherMatmulWithGatherResult`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_gather_result.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_gather_result.hpp#L178) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockGatherA_, class BlockMmadScheduler_, class BlockCommScheduler_,
    class BlockGatherAScheduler_, uint32_t WORKSPACE_STAGES_>
class AllGatherMatmulWithGatherResult {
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
| `BlockGatherA_` | `class` | Writes the gathered A to a separate output buffer. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `BlockGatherAScheduler_` | `class` | Schedules copies of the gathered A and determines block coordinates and transfer ranges. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_gather_result.hpp#L133) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_gather_result.hpp#L116)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrGatherA` | `GM_ADDR` | Additional output containing the full gathered A of shape `[RankSize × M, K]`, in the same source rank order as C. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |
| `copyGatherABlockShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Shape of one block when copying the gathered A. |
| `copyGatherATileShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Shape of one tile transfer within a copy block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_gather_result.hpp#L62)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `ptrSymmetric`, and `commInterval`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |
| `blockGatherAParams` | `BlockGatherAParams` | Block shape and tile settings for copying the gathered A. |
| `ptrGatherA` | `__gm__ ElementGatherA*` | Additional output containing the full gathered A of shape `[RankSize × M, K]`, in the same source rank order as C. |
| `layoutGatherA` | `LayoutGatherA` | Shape and strides of the gathered A for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Return the gathered A and the matrix product C in one call.
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulWithGatherResult<
    BlockMmad, BlockComm, BlockCopyGatherA, BlockScheduler, BlockCommScheduler,
    BlockCopyGatherAScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_with_gather_result`](../../../../../examples/allgather_matmul_with_gather_result/README_en.md) · [`allgather_matmul_with_gather_result_device.h`](../../../../../examples/allgather_matmul_with_gather_result/allgather_matmul_with_gather_result_device.h#L84)

## Constraints

- Allocate `[RankSize × M, K]` elements for `ptrGatherA` and `[RankSize × M, N]` elements for `ptrC`.
- Both `commInterval` and `WORKSPACE_STAGES_` must be positive. Allocate symmetric memory on all ranks using the same number of rows per window and the same number of buffer slots.
