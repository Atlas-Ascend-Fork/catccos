# MatMul AllReduce

[简体中文](../../../../zh/api/dgemm/kernel/matmul_allreduce.md)

> [Source](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MatMul AllReduce kernel targets dense models on Atlas A2 / Atlas A3. It computes the local product, reduces the shards with ReduceScatter, and uses AllGather to obtain the full result D on each rank.

## Class Template Overview

[`MatmulAllReduce`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L167) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockReduceScatter_, class BlockAllGather_, class BlockMmadScheduler_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class MatmulAllReduce {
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
| `BlockReduceScatter_` | `class` | Reduces results across ranks and distributes the resulting shards to the ranks. |
| `BlockAllGather_` | `class` | Runs AllGather to collect data blocks by source rank. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L126) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L110)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The three dimensions specify the matrix multiplication problem size M, N, and K. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of blocks assigned to each compute core per round. Multiply by the number of participating cores to obtain the total compute block count per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrD` | `GM_ADDR` | Local AllReduce result of shape `[M, N]`. Each rank runs ReduceScatter on the local products and then AllGather to obtain the full result. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce.hpp#L61)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `ptrA`, `ptrB`, `ptrSymmetric`, `ptrD`, and `commInterval`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `reduceScatterParams` | `ReduceScatterParams` | Communication block settings for reduction and shard distribution. |
| `allGatherParams` | `AllGatherParams` | Transfer settings for the AllGather communication block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |
| `layoutD` | `LayoutD` | Shape and strides of output D for computing block offsets. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Perform AllReduce using ReduceScatter followed by AllGather.
using Kernel = Catccos::DGemm::Kernel::MatmulAllReduce<
    BlockMmad, BlockReduceScatter, BlockAllGather, BlockMmadScheduler, BlockScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`matmul_allreduce`](../../../../../examples/matmul_allreduce/README_en.md) · [`matmul_allreduce_device.h`](../../../../../examples/matmul_allreduce/matmul_allreduce_device.h#L79)

## Constraints

- The local products on all ranks must have the same shape. Output D must hold the complete `[M, N]` matrix.
- `commInterval` must be positive. The number of participating compute cores and blocks per core determines how the work is divided into communication rounds.
