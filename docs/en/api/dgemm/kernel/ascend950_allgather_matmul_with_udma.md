# AllGather MatMul (UDMA)

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_allgather_matmul_with_udma.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Ascend 950PR&950DT series products. It copies local A to symmetric memory while writing it to other ranks over UDMA, then multiplies the gathered A by local B.

## Class Template Overview

[`Ascend950AllGatherMatmulWithUdma`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L149) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockUdmaAllGather_, class BlockScheduler_,
    class BlockAllGatherScheduler_, uint32_t WORKSPACE_STAGES_>
class Ascend950AllGatherMatmulWithUdma {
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
| `BlockAllGather_` | `class` | Uses MTE to write the local shard to the local gather buffer. |
| `BlockUdmaAllGather_` | `class` | Uses UDMA PUT to write the local shard to the gather buffers on other ranks. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `BlockAllGatherScheduler_` | `class` | Selects the peers and data blocks for AllGather. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L121) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L107)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the number of rows contributed by each rank, K is the shared dimension, and N is the local output column count. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Local input A of shape `[M, K]`. Each round contributes a contiguous range of rows along M. |
| `ptrB` | `GM_ADDR` | Local weight matrix B of shape `[K, N]`. AllGather excludes B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`. Row block i holds the product of A from source i and local B. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L63)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Local input A of shape `[M, K]`. Each round contributes a contiguous range of rows along M. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Local weight matrix B of shape `[K, N]`. AllGather excludes B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[RankSize × M, N]`. Row block i holds the product of A from source i and local B. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutTagA` | `LayoutTagA` | Layout tag for matrix A used to construct tensor views and locate shards. |
| `allGatherParams` | `AllGatherParams` | Transfer settings for the AllGather communication block. |
| `commParams` | `BlockCommParams` | Communication scheduler settings for assigning shards and choosing destination ranks. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// One AIV group copies locally and the other issues UDMA writes.
using Kernel = Catccos::DGemm::Kernel::Ascend950AllGatherMatmulWithUdma<
    BlockMmad, BlockLocalComm, BlockRemoteComm, BlockMmadScheduler, BlockCommScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_allgather_matmul_udma`](../../../../../examples/ascend950_allgather_matmul_udma/README_en.md) · [`ascend950_allgather_matmul_udma_device.h`](../../../../../examples/ascend950_allgather_matmul_udma/ascend950_allgather_matmul_udma_device.h#L77)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- Use a SHMEM communication group with UDMA enabled. AIV cores split remote writes by rank. Launch at least RankSize core groups.
