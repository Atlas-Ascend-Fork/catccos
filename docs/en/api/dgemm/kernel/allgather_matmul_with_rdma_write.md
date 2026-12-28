# AllGather MatMul (RDMA Write)

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_with_rdma_write.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Atlas A2 / Atlas A3. It copies the current row block of local A to local symmetric memory and writes it to other ranks over RDMA. Each rank multiplies the gathered result by local B.

## Class Template Overview

[`AllGatherMatmulWithRdmaWrite`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L31) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L158) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockRdmaWrite_, class BlockScheduler_,
    class BlockAllGatherScheduler_, uint32_t WORKSPACE_STAGES_>
class AllGatherMatmulWithRdmaWrite {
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
| `BlockRdmaWrite_` | `class` | Writes the local shard to the peer's receive buffer over RDMA. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `BlockAllGatherScheduler_` | `class` | Selects the peers and data blocks for AllGather. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L118) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L104)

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
| `commCoreSplit` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L58)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `allGatherParams` | `AllGatherParams` | Transfer settings for the AllGather communication block. |
| `commParams` | `BlockCommParams` | Communication scheduler settings for assigning shards and choosing destination ranks. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// The first AIV group copies locally. The second initiates remote writes.
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulWithRdmaWrite<
    BlockMmad, BlockAllGather, BlockRdmaWrite, BlockMmadScheduler, BlockAllGatherScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_rdma`](../../../../../examples/allgather_matmul_rdma/README_en.md) · [`allgather_matmul_rdma_device.h`](../../../../../examples/allgather_matmul_rdma/allgather_matmul_rdma_device.h#L80)

**Direct dependencies** · [Cross-Rank Flag Access](../../arch/cross_rank_sync.md)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- Initialize RDMA communication. AIV cores split remote writes by rank. Launch at least RankSize core groups.
