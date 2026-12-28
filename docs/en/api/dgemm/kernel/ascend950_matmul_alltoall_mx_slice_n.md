# MXFP8 MatMul AllToAll (Slice N)

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

MXFP8 MatMul AllToAll on Ascend 950PR&950DT series products. The kernel splits the product along N. AIC cores write the local column block directly to D. AIV cores read column blocks from other sources using UDMA GET.

## Class Template Overview

[`MatmulAllToAllMxSliceN`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L58) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L222) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class MatmulAllToAllMxSliceN {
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

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L165) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L147)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The local product has shape `[M, N]`. Each destination receives `N / RankSize` columns, which must be a multiple of `L1_TILE_N`. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrMxScaleA` | `GM_ADDR` | Address of the MX group scales for the left operand A. |
| `ptrMxScaleB` | `GM_ADDR` | Address of the MX group scales for weight matrix B. |
| `ptrD` | `GM_ADDR` | Output D of shape `[RankSize × M, N / RankSize]`, concatenated by source rank with M rows per source. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Used to construct `blockCommSchedulerParams`. This path assigns source ranks by core index. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Reserved field. The current UDMA path determines the transfer range from the valid rows per round and the shard column count. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Conversion constructs temporary tile parameters. This path does not pass the value to the device transfer block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L95)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`, with `uint32_t` for each dimension. Pass `[M, N, K, RankSize]`. M and N retain their original sizes before partitioning. The last dimension is the total rank count. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | Address of the MX group scales for the left operand A. |
| `layoutMxScaleA` | `LayoutMxScaleA` | Shape and strides of the MX scales of A for computing block offsets. |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | Address of the MX group scales for weight matrix B. |
| `layoutMxScaleB` | `LayoutMxScaleB` | Shape and strides of the MX scales of B for computing block offsets. |
| `ptrD` | `__gm__ ElementD*` | Output D of shape `[RankSize × M, N / RankSize]`, concatenated by source rank with M rows per source. |
| `layoutD` | `LayoutC` | Shape and strides of output D for computing block offsets. |
| `layoutTagComm` | `LayoutTagComm` | Layout tag for output D used to locate each source's row blocks during computation and communication. |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | Retains the settings converted from `commCoreSplit`. AIV cores currently process peer shards directly by core index. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Distribute MX matrix products by column and concatenate received shards by row.
using Kernel = Catccos::DGemm::Kernel::MatmulAllToAllMxSliceN<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_mxfp8_matmul_alltoall`](../../../../../examples/ascend950_mxfp8_matmul_alltoall/README_en.md) · [`ascend950_mxfp8_matmul_alltoall_device.h`](../../../../../examples/ascend950_mxfp8_matmul_alltoall/ascend950_mxfp8_matmul_alltoall_device.h#L77)

**Direct dependencies** · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `N` must be divisible by RankSize. The column count per rank, `N / RankSize`, must be a multiple of `L1_TILE_N`. Allocate the output for `[RankSize × M, N / RankSize]` elements.
- Both `ptrMxScaleA` and `ptrMxScaleB` must be valid. Store one scale per 32 elements along K in each matrix's MX layout.
