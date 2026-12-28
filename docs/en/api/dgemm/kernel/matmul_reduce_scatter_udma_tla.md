# MatMul ReduceScatter (UDMA)

[简体中文](../../../../zh/api/dgemm/kernel/matmul_reduce_scatter_udma_tla.md)

> [Source](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_udma_tla.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MatMul ReduceScatter kernel targets dense models on Ascend 950PR&950DT series products. It computes the local product and schedules local copies and remote UDMA transfers separately. Each rank keeps only its own row shard after reduction.

## Class Template Overview

[`MatmulReduceScatterUdmaTla`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_udma_tla.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_udma_tla.hpp#L182) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockLocalCopy_, class BlockUdmaReduceScatter_, class BlockMmadScheduler_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class MatmulReduceScatterUdmaTla {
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
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockLocalCopy_` | `class` | Copies local data blocks and defines the local source and destination layouts and copy granularity. |
| `BlockUdmaReduceScatter_` | `class` | Uses UDMA to transfer shards of matrix multiplication results for ReduceScatter. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_udma_tla.hpp#L131) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_udma_tla.hpp#L114)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the total row count before partitioning and must be divisible by RankSize. Each rank first multiplies local matrices of shapes `[M, K]` and `[K, N]`. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of blocks assigned to each compute core per round. Multiply by the number of participating cores to obtain the total compute block count per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrD` | `GM_ADDR` | Local reduced output of shape `[M / RankSize, N]`. Rank j retains the j-th of the equal row partitions. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |
| `ptrScratch` | `GM_ADDR` | Temporary buffer for shards received over UDMA, partitioned by buffer slot and source rank for local reduction. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_udma_tla.hpp#L65)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `commInterval`, `ptrSymmetric`, and `ptrScratch`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`, with `uint32_t` for each dimension. The host converts the shape to `[M / RankSize, N, K, RankSize]`. The first dimension is the local output row count and the last is the total rank count. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrD` | `__gm__ ElementD*` | Local reduced output of shape `[M / RankSize, N]`. Rank j retains the j-th of the equal row partitions. |
| `layoutD` | `LayoutD` | Shape and strides of output D for computing block offsets. |
| `layoutTagComm` | `LayoutTagComm` | Layout tag for the communication buffer used to construct tensor views and locate shards. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | Block and core partitioning settings for the communication scheduler to compute the rank and coordinates of the current task. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Exchange and reduce the assigned result rows within the UDMA group.
using Kernel = Catccos::DGemm::Kernel::MatmulReduceScatterUdmaTla<
    BlockMmad, BlockLocalCopy, BlockRemoteComm, BlockMmadScheduler, BlockCommScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_matmul_reduce_scatter_udma`](../../../../../examples/ascend950_matmul_reduce_scatter_udma/README_en.md) · [`ascend950_matmul_reduce_scatter_udma_device.h`](../../../../../examples/ascend950_matmul_reduce_scatter_udma/ascend950_matmul_reduce_scatter_udma_device.h#L88)

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `M` must be divisible by RankSize. Each rank keeps its `[M / RankSize, N]` shard in D.
- Initialize UDMA communication. Partition `ptrScratch` into `WORKSPACE_STAGES_` slots with enough space for temporary data in each slot.
- The product of the core group count and `commInterval` must be a positive multiple of RankSize so that each round's compute blocks split evenly among destinations.
