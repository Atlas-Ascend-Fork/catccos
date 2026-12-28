# AllGather MatMul (Remote Read and Local MatMul)

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Atlas A2 / Atlas A3. It computes the local row block while reading A from other ranks, then fills the remaining row blocks of C in source rank order.

## Class Template Overview

[`AllGatherMatmulWithRemoteReadLocalMmOpt`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L162) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockLocalCopy_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllGatherMatmulWithRemoteReadLocalMmOpt {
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
| `BlockLocalCopy_` | `class` | Copies local data blocks and defines the local source and destination layouts and copy granularity. |
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L121) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L105)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L56)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `localCopyParams` | `BlockLocalCopyParams` | Transfer settings for local data copies. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Overlap local multiplication with remote reads, then compute remote row blocks.
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulWithRemoteReadLocalMmOpt<
    BlockMmad, BlockLocalCopy, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_remote_read`](../../../../../examples/allgather_matmul_remote_read/README_en.md) · [`allgather_matmul_remote_read_device.h`](../../../../../examples/allgather_matmul_remote_read/allgather_matmul_remote_read_device.h#L93)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- The start of `ptrSymmetric` stages local A and the remaining region holds gathered row blocks. Provide enough space for both regions and use the same offsets on all ranks.
