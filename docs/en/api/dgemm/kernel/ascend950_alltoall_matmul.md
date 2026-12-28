# AllToAll MatMul (FP16)

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_alltoall_matmul.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllToAll MatMul kernel targets dense models on Ascend 950PR&950DT series products. Each rank splits A into equal row blocks and sends each block to its destination. The receiver multiplies the row blocks from each source by local B and writes C in source rank order.

## Class Template Overview

[`AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul.hpp#L38) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul.hpp#L168) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllToAll_, class BlockScheduler_, class BlockAllToAllScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllToAllMatmul {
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
| `BlockAllToAll_` | `class` | Exchanges shards between ranks by sending the current block to its destination. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `BlockAllToAllScheduler_` | `class` | Assigns AllToAll transfers by rank and shard position. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul.hpp#L133) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul.hpp#L117)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the total number of rows in local A and must be divisible by RankSize. Each destination receives `M / RankSize` rows. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Local input of shape `[M, K]`, split into row blocks by destination rank. |
| `ptrB` | `GM_ADDR` | Local weight matrix B of shape `[K, N]`, used to multiply the row blocks from each source. |
| `ptrC` | `GM_ADDR` | Output C of shape `[M, N]`, concatenated by source rank. Each source contributes `M / RankSize` rows. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul.hpp#L69)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Local input of shape `[M, K]`, split into row blocks by destination rank. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Local weight matrix B of shape `[K, N]`, used to multiply the row blocks from each source. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[M, N]`, concatenated by source rank. Each source contributes `M / RankSize` rows. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutAllToAllSrc` | `LayoutAllToAllSrc` | Shape and strides of the AllToAll source shard for computing block offsets. |
| `allToAllParams` | `BlockAllToAllParams` | Communication block settings for exchanging shards by destination rank. |
| `commParams` | `BlockCommParams` | Communication scheduler settings for assigning shards and choosing destination ranks. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Exchange equal-sized row blocks of A and compute local C.
using Kernel = Catccos::DGemm::Kernel::AllToAllMatmul<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_alltoall_matmul`](../../../../../examples/ascend950_alltoall_matmul/README_en.md) · [`ascend950_alltoall_matmul_device.h`](../../../../../examples/ascend950_alltoall_matmul/ascend950_alltoall_matmul_device.h#L76)

## Constraints

- `M` must be divisible by RankSize. Each source contributes `M / RankSize` rows, giving a local output of shape `[M, N]`.
- Both `commInterval` and `WORKSPACE_STAGES_` must be positive. Allocate symmetric memory on all ranks using the same number of rows per window and the same number of buffer slots.
