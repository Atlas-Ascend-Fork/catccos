# MatMul ReduceScatter (Shallow Fusion)

[简体中文](../../../../zh/api/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md)

> [Source](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MatMul ReduceScatter kernel targets dense models on Atlas A2 / Atlas A3. It assigns reduction destinations by row and reduces the local products across ranks as blocks along N become ready. Use `nBlocksPerChunk` to control how ready notifications are combined.

## Class Template Overview

[`MatmulReduceScatterShallowFusion`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L19) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L139) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingA, class PaddingB>
class MatmulReduceScatterShallowFusion {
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
| `BlockEpilogue_` | `class` | Reserved template parameter. The current implementation does not instantiate this type. The example passes `void`. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `PaddingA` | `class` | Implementation for padding the left operand A. Pass `void` to skip padding. |
| `PaddingB` | `class` | Implementation for padding weight matrix B. Pass `void` to skip padding. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L127) for the conversion.

**Set `nBlocksPerChunk` explicitly.** The example uses 0. The initial value of 1 satisfies neither `useFullSync` nor `useChunkReady`, so the current [AIV branch](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L377) skips `ReduceScatterTile` with this value.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L101)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The total row count before partitioning is m, equal to `M × RankSize` in the example's launch script. |
| `L1Shape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Dimensions M, N, and K of one L1 compute block used to partition compute tasks. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. The example passes `[m / RankSize, n]`. Each rank handles `m / RankSize` consecutive rows. |
| `ptrA` | `uint8_t*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `uint8_t*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `uint8_t*` | Base address of the local reduced output of shape `[m / RankSize, n]`. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `ptrWA` | `uint8_t*` | Address from which the matrix core reads A. Points to the padded workspace when padding is enabled and can otherwise point directly to the original A. |
| `layoutWA` | `LayoutWA` | Shape and strides of the A workspace for computing block offsets. |
| `ptrWB` | `uint8_t*` | Address from which the matrix core reads B. Points to the padded workspace when padding is enabled and can otherwise point directly to the original B. |
| `layoutWB` | `LayoutWB` | Shape and strides of the B workspace for computing block offsets. |
| `ptrSymmetric` | `uint8_t*` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `ptrSyncFlags` | `uint8_t*` | Synchronization flags recording the ready and completion states of each block. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `syncValue` | `uint32_t = {1}` | Synchronization flag value that this task waits for or writes. |
| `needDoneSignal` | `uint32_t = {0}` | With block synchronization enabled, a nonzero value tells the kernel to notify other ranks that the workspace can be reused after communication completes. |
| `nBlocksPerChunk` | `uint32_t = {1}` | Set to 0 to reduce after all ranks synchronize. Values greater than 1 group the specified number of blocks along N for each reduction. The example explicitly passes 0. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp#L46)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `L1Shape`, `commBlockShape`, `layoutA`, `layoutB`, `layoutC`, `layoutWA`, `layoutWB`, and `rankSize`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Base address of the local reduced output of shape `[m / RankSize, n]`. |
| `ptrWA` | `GM_ADDR` | Address from which the matrix core reads A. Points to the padded workspace when padding is enabled and can otherwise point directly to the original A. |
| `ptrWB` | `GM_ADDR` | Address from which the matrix core reads B. Points to the padded workspace when padding is enabled and can otherwise point directly to the original B. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `ptrSyncFlags` | `GM_ADDR` | Synchronization flags recording the ready and completion states of each block. |
| `syncValue` | `uint32_t` | Synchronization flag value that this task waits for or writes. |
| `needDoneSignal` | `uint32_t` | With block synchronization enabled, a nonzero value tells the kernel to notify other ranks that the workspace can be reused after communication completes. |
| `nBlocksPerChunk` | `uint32_t` | Set to 0 to reduce after all ranks synchronize. Values greater than 1 group the specified number of blocks along N for each reduction. The example explicitly passes 0. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Reduce source results according to the current shard's synchronization flag.
using Kernel = Catccos::DGemm::Kernel::MatmulReduceScatterShallowFusion<
    BlockMmad, void, BlockScheduler, PaddingA, PaddingB>;

Kernel op;
op(params);
```

- [`matmul_reduce_scatter_shallow_fusion`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/README_en.md) · [`matmul_reduce_scatter_shallow_fusion_device.h`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/matmul_reduce_scatter_shallow_fusion_device.h#L86)

**Direct dependencies** · [Shared Memory to Local UB](../../comm/tile/tile_remote_copy_shmem_to_local_ub.md)

## Constraints

- `problemShape.m()` is the total row count before partitioning and must be divisible by RankSize. Allocate output C for the row count per rank.
- When partitioning along N, use the same `nBlocksPerChunk` and `syncValue` on all ranks. Increment `syncValue` each round when reusing the synchronization buffer.
