# MXFP8 MatMul AllToAll (Slice M)

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

MXFP8 MatMul AllToAll on Ascend 950PR&950DT series products. The kernel splits the product along M and each destination concatenates row blocks in source rank order. The current MXFP8 example instantiates the [template that splits along N](ascend950_matmul_alltoall_mx_slice_n.md).

## Class Template Overview

[`MatmulAllToAllMxSliceM`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L47) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L209) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class MatmulAllToAllMxSliceM {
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
| `BlockCommScheduler_` | `class` | Defines the communication scheduler parameter type. The current UDMA path selects the source rank directly by core index. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L154) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L136)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The local product has shape `[M, N]`. M must be divisible by RankSize. Each destination receives `M / RankSize` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Each window contains commInterval × L1_TILE_M rows. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrMxScaleA` | `GM_ADDR` | Address of the MX group scales for the left operand A. |
| `ptrMxScaleB` | `GM_ADDR` | Address of the MX group scales for weight matrix B. |
| `ptrD` | `GM_ADDR` | Output D of shape `[M, N]`, concatenated by source rank with `M / RankSize` rows per source. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Used to construct `blockCommSchedulerParams`. This path assigns source ranks by core index. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Reserved field. The current UDMA path determines the transfer range from the valid rows per round and the shard column count. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Conversion constructs temporary tile parameters. This path does not pass the value to the device transfer block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L84)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`, with `uint32_t` for each dimension. The host converts the shape to `[M / RankSize, N, K, RankSize]`. The first dimension is the row count per destination and the last is the total rank count. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | Address of the MX group scales for the left operand A. |
| `layoutMxScaleA` | `LayoutMxScaleA` | Shape and strides of the MX scales of A for computing block offsets. |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | Address of the MX group scales for weight matrix B. |
| `layoutMxScaleB` | `LayoutMxScaleB` | Shape and strides of the MX scales of B for computing block offsets. |
| `ptrD` | `__gm__ ElementD*` | Output D of shape `[M, N]`, concatenated by source rank with `M / RankSize` rows per source. |
| `layoutD` | `LayoutC` | Shape and strides of output D for computing block offsets. |
| `layoutTagComm` | `LayoutTagComm` | Layout tag for output D used to locate each source's row blocks during computation and communication. |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | Retains the settings converted from `commCoreSplit`. AIV cores currently process peer shards directly by core index. |

## Example

This device-side example assumes that the block components and schedulers are defined and that `params` is a prepared `Kernel::Params` object. It uses two workspace slots.

```cpp
// Distribute MX matrix products by row, retaining all N columns.
using Kernel = Catccos::DGemm::Kernel::MatmulAllToAllMxSliceM<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, 2>;

Kernel op;
op(params);
```

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `M` must be divisible by RankSize. Each destination receives `M / RankSize` rows. Allocate the output for `[M, N]` elements.
- Both `ptrMxScaleA` and `ptrMxScaleB` must be valid. Store one scale per 32 elements along K in each matrix's MX layout.
