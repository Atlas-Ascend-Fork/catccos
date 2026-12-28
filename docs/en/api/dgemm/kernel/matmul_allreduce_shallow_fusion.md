# MatMul AllReduce (Shallow Fusion)

[简体中文](../../../../zh/api/dgemm/kernel/matmul_allreduce_shallow_fusion.md)

> [Source](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This MatMul AllReduce kernel targets dense models on Atlas A2 / Atlas A3. It computes the local matrix product. The communication stage uses ready flags to trigger AllReduce. Every rank obtains the same complete matrix C.

## Class Template Overview

[`MatmulAllReduceShallowFusion`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L267) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L379) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingA, class PaddingB>
class MatmulAllReduceShallowFusion {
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

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L367) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L344)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The three dimensions specify the matrix multiplication problem size M, N, and K. |
| `L1Shape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Dimensions M, N, and K of one L1 compute block used to partition compute tasks. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. The example passes the shape `[M, N]` of the full matrix to reduce. |
| `ptrA` | `uint8_t*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `uint8_t*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `uint8_t*` | Local AllReduce result of shape `[M, N]`. Each rank retains the full result. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `ptrWA` | `uint8_t*` | Address from which the matrix core reads A. Points to the padded workspace when padding is enabled and can otherwise point directly to the original A. |
| `layoutWA` | `LayoutWA` | Shape and strides of the A workspace for computing block offsets. |
| `ptrWB` | `uint8_t*` | Address from which the matrix core reads B. Points to the padded workspace when padding is enabled and can otherwise point directly to the original B. |
| `layoutWB` | `LayoutWB` | Shape and strides of the B workspace for computing block offsets. |
| `ptrSymmetric` | `uint8_t*` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrSignal` | `uint8_t*` | Address of the signal buffer where the communication and computation stages exchange progress flags. |
| `tag` | `uint32_t` | Signal value written and awaited in this AllReduce round to distinguish batches. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/matmul_allreduce_shallow_fusion.hpp#L294)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `L1Shape`, `commBlockShape`, `layoutA`, `layoutB`, `layoutC`, `layoutWA`, `layoutWB`, `rankSize`, and `tag`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Local AllReduce result of shape `[M, N]`. Each rank retains the full result. |
| `ptrWA` | `GM_ADDR` | Address from which the matrix core reads A. Points to the padded workspace when padding is enabled and can otherwise point directly to the original A. |
| `ptrWB` | `GM_ADDR` | Address from which the matrix core reads B. Points to the padded workspace when padding is enabled and can otherwise point directly to the original B. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `ptrSignal` | `GM_ADDR` | Address of the signal buffer where the communication and computation stages exchange progress flags. |

### Preprocessing kernel

`PaddingMatrixNZ` in the same header pads A or B to the NZ layout before the matrix core reads it. It performs preprocessing and layout conversion only. `MatmulAllReduceShallowFusion` still owns the reduction communication.

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Reduce local products across ranks according to block flags.
using Kernel = Catccos::DGemm::Kernel::MatmulAllReduceShallowFusion<
    BlockMmad, void, BlockScheduler, PaddingA, PaddingB>;

Kernel op;
op(params);
```

- [`matmul_allreduce_shallow_fusion`](../../../../../examples/matmul_allreduce_shallow_fusion/README_en.md) · [`matmul_allreduce_shallow_fusion_device.h`](../../../../../examples/matmul_allreduce_shallow_fusion/matmul_allreduce_shallow_fusion_device.h#L87)

**Direct dependencies** · [Local UB to Shared Memory](../../comm/tile/tile_remote_copy_local_ub_to_shmem.md) · [Shared Memory to Local UB](../../comm/tile/tile_remote_copy_shmem_to_local_ub.md)

## Constraints

- All ranks must have the same output shape. When enabling `PaddingA` or `PaddingB`, allocate `ptrWA` or `ptrWB`, respectively, according to the padded layout.
- The example supports 2, 4, 8, or 16 ranks. All ranks must use the same synchronization flag in each round. Keep `ptrSignal` separate from the data buffer.
