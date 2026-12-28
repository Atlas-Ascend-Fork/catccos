# AllGather MatMul (Local MatMul First)

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Atlas A2 / Atlas A3. It computes the local row block from local A and B while gathering A from other ranks, then computes the remote row blocks and writes them to C.

[View the two-rank data layout and pipeline rounds](../../../design/pipeline.md)

## Class Template Overview

[`AllGatherMatmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L183) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class PrologueB_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllGatherMatmul {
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
| `PrologueB_` | `class` | Pads weight matrix B before multiplication. Pass `void` to read the original B directly. |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockComm_` | `class` | Writes one row block of local A to the peer's symmetric receive buffer. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks from the local and remote ranks to compute cores. |
| `BlockCommScheduler_` | `class` | Assigns AllGather tasks to AIV cores by input row block and destination rank. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L134) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L119)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. The example uses 3 blocks of 128 rows per round. |
| `ptrA` | `GM_ADDR` | Address of the local input A of shape M × K. |
| `ptrB` | `GM_ADDR` | Address of the local weight matrix B of logical shape K × N. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrWB` | `GM_ADDR` | Workspace address for padding weight matrix B before computation. |
| `ptrSymmetric` | `GM_ADDR` | Symmetric memory for receiving remote inputs A, partitioned by buffer slot and source rank. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L68)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, `ptrA`, `ptrB`, `ptrC`, `ptrWB`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutWB` | `LayoutWB` | Shape and strides of the B workspace for computing block offsets. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Overlap local matrix multiplication with transfers of A from other ranks.
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmul<
    GlobalPaddingB, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L82)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- Provide `ptrWB` when `PrologueB_` is enabled. Size the symmetric region for the rows per round, number of source ranks, and number of buffer slots.
