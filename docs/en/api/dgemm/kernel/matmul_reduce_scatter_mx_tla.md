# MX MatMul ReduceScatter

[简体中文](../../../../zh/api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md)

> [Source](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MX MatMul ReduceScatter kernel targets dense models on Ascend 950PR&950DT series products. It computes local products using MX group scales, partitions them by row, and reduces contributions from all sources. Each rank keeps only its own shard.

## Class Template Overview

[`MatmulReduceScatterMxTla`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L33) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L186) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class MatmulReduceScatterMxTla {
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
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L143) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L125)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the total row count before partitioning and must be divisible by RankSize. Each rank first multiplies local matrices of shapes `[M, K]` and `[K, N]`. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of blocks assigned to each compute core per round. Multiply by the number of participating cores to obtain the total compute block count per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrMxScaleA` | `GM_ADDR` | Address of the MX group scales for the left operand A. |
| `ptrMxScaleB` | `GM_ADDR` | Address of the MX group scales for weight matrix B. |
| `ptrD` | `GM_ADDR` | Local reduced output of shape `[M / RankSize, N]`. Rank j retains the j-th of the equal row partitions. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp#L71)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`, with `uint32_t` for each dimension. The host converts the shape to `[M / RankSize, N, K, RankSize]`. The first dimension is the local output row count and the last is the total rank count. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | Address of the MX group scales for the left operand A. |
| `layoutMxScaleA` | `LayoutMxScaleA` | Shape and strides of the MX scales of A for computing block offsets. |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | Address of the MX group scales for weight matrix B. |
| `layoutMxScaleB` | `LayoutMxScaleB` | Shape and strides of the MX scales of B for computing block offsets. |
| `ptrD` | `__gm__ ElementD*` | Local reduced output of shape `[M / RankSize, N]`. Rank j retains the j-th of the equal row partitions. |
| `layoutD` | `LayoutC` | Shape and strides of output D for computing block offsets. |
| `layoutTagComm` | `LayoutTagComm` | Layout tag for the communication buffer used to construct tensor views and locate shards. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | Block and core partitioning settings for the communication scheduler to compute the rank and coordinates of the current task. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Run MX matrix multiplication followed by ReduceScatter along the row dimension.
using Kernel = Catccos::DGemm::Kernel::MatmulReduceScatterMxTla<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_fp4_mx_matmul_reduce_scatter`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/README_en.md) · [`ascend950_fp4_mx_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/ascend950_fp4_mx_matmul_reduce_scatter_device.h#L76)
- [`ascend950_mxfp8_matmul_reduce_scatter`](../../../../../examples/ascend950_mxfp8_matmul_reduce_scatter/README_en.md) · [`ascend950_mxfp8_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_mxfp8_matmul_reduce_scatter/ascend950_mxfp8_matmul_reduce_scatter_device.h#L79)

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `M` must be divisible by RankSize. Each rank keeps its `[M / RankSize, N]` shard in D.
- Both `ptrMxScaleA` and `ptrMxScaleB` must be valid. Store one scale per 32 elements along K in each matrix's MX layout.
- The product of the core group count and `commInterval` must be a positive multiple of RankSize so that each round's compute blocks split evenly among destinations.
