# MatMul Dequant ReduceScatter Write

[简体中文](../../../../zh/api/dgemm/kernel/matmul_dequant_reduce_scatter_write.md)

> [Source](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MatMul Dequant ReduceScatter Write kernel targets dense models on Atlas A2 / Atlas A3. It computes and dequantizes the local product and writes the corresponding row blocks to each destination. Each rank retains one row shard after reduction.

## Class Template Overview

[`MatmulDequantReduceScatterWrite`](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L200) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class LocalCopyBlock_, class BlockEpilogueDequant_, class BlockMmadScheduler_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class MatmulDequantReduceScatterWrite {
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
| `LocalCopyBlock_` | `class` | Copies the local contribution to the reduction to its local destination. |
| `BlockEpilogueDequant_` | `class` | Dequantizes the matrix multiplication accumulator using input and weight scales. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L148) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L122)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the total row count before partitioning and must be divisible by RankSize. Each rank first multiplies local matrices of shapes `[M, K]` and `[K, N]`. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of blocks assigned to each compute core per round. Multiply by the number of participating cores to obtain the total compute block count per round. |
| `blockNum` | `uint32_t` | Number of compute blocks launched. Used to derive the number of blocks that participate in communication on each rank per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrScaleX1` | `GM_ADDR` | Address of the dequantization scales for the left input, indexed along M. |
| `ptrScaleX2` | `GM_ADDR` | Address of the weight dequantization scales, indexed along N. |
| `ptrBias` | `GM_ADDR` | Address of the bias added to the matrix multiplication result. |
| `ptrWorkspace` | `GM_ADDR` | Staging buffer for each round's matrix multiplication accumulator, read during dequantization. |
| `ptrD` | `GM_ADDR` | Local reduced output of shape `[M / RankSize, N]`. Rank j retains the j-th of the equal row partitions. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L64)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`, with `uint32_t` for each dimension. The host converts the shape to `[M / RankSize, N, K, RankSize]`. The first dimension is the local output row count and the last is the total rank count. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrBias` | `__gm__ ElementBias*` | Address of the bias added to the matrix multiplication result. |
| `layoutBias` | `LayoutBias` | Shape and strides of the bias for computing block offsets. |
| `ptrWorkspace` | `__gm__ ElementC*` | Staging buffer for each round's matrix multiplication accumulator, read during dequantization. |
| `layoutWorkspace` | `LayoutWorkspace` | Shape and strides of the intermediate workspace for computing block offsets. |
| `ptrD` | `__gm__ ElementD*` | Local reduced output of shape `[M / RankSize, N]`. Rank j retains the j-th of the equal row partitions. |
| `layoutD` | `LayoutD` | Shape and strides of output D for computing block offsets. |
| `layoutSymmetric` | `LayoutSymmetric` | Shape and strides of the symmetric communication region for computing block offsets. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `localCopyParams` | `LocalCopyParams` | Transfer settings for local data copies. |
| `dequantParams` | `DequantParams` | Addresses and layouts of the two sets of scales used for dequantization. |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | Block and core partitioning settings for the communication scheduler to compute the rank and coordinates of the current task. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// After dequantization, write each destination's reduction shard by row.
using Kernel = Catccos::DGemm::Kernel::MatmulDequantReduceScatterWrite<
    BlockMmad, BlockComm, LocalCopyBlock, BlockEpilogueDequant, BlockMmadScheduler,
    BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`matmul_dequant_reduce_scatter_write`](../../../../../examples/matmul_dequant_reduce_scatter_write/README_en.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L111)

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `M` must be divisible by RankSize. Each rank keeps its `[M / RankSize, N]` shard in D.
- `blockNum` must match the actual number of core groups launched. Provide valid dequantization scales and workspace for intermediate results.
- The product of the core group count and `commInterval` must be a positive multiple of RankSize so that each round's compute blocks split evenly among destinations.
