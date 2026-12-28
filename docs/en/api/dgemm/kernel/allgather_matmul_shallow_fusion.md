# AllGather MatMul (Shallow Fusion)

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_shallow_fusion.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Atlas A2 / Atlas A3. It gathers A through symmetric memory and multiplies it by local B to produce C. After gathering A, AIV cores signal AIC cores through cross-core flags to start matrix multiplication.

## Class Template Overview

[`AllGatherMatmulShallowFusion`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L21) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L121) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingB, class TensorA_>
class AllGatherMatmulShallowFusion {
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
| `PaddingB` | `class` | Implementation for padding weight matrix B. Pass `void` to skip padding. |
| `TensorA_` | `class` | Defines the element type and layout of input A before gathering. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L111) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L92)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `ptrA` | `uint8_t*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `uint8_t*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `uint8_t*` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `ptrWB` | `uint8_t*` | Address from which the matrix core reads B. Points to the padded workspace when padding is enabled and can otherwise point directly to the original B. |
| `layoutWB` | `LayoutWB` | Shape and strides of the B workspace for computing block offsets. |
| `ptrSymmetric` | `uint8_t*` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `layoutWA` | `LayoutWA` | Layout of A in the gather buffer for locating each source rank's input shard. |
| `ptrSignal` | `uint8_t*` | Address of the signal buffer where ranks exchange ready flags between gather rounds. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_shallow_fusion.hpp#L52)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `layoutA`, `layoutB`, `layoutC`, `layoutWB`, and `layoutWA`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrWB` | `GM_ADDR` | Address from which the matrix core reads B. Points to the padded workspace when padding is enabled and can otherwise point directly to the original B. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `ptrSignal` | `GM_ADDR` | Address of the signal buffer where ranks exchange ready flags between gather rounds. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Read gathered data as ready flags arrive and compute the full local output.
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulShallowFusion<
    BlockMmad, void, BlockScheduler, PaddingB, TensorA>;

Kernel op;
op(params);
```

- [`allgather_matmul_shallow_fusion`](../../../../../examples/allgather_matmul_shallow_fusion/README_en.md) · [`allgather_matmul_shallow_fusion_device.h`](../../../../../examples/allgather_matmul_shallow_fusion/allgather_matmul_shallow_fusion_device.h#L109)

**Direct dependencies** · [Cross-Rank Tile Transfers](../../comm/tile/tile_remote_copy.md) · [Local UB to Shared Memory](../../comm/tile/tile_remote_copy_local_ub_to_shmem.md)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- The example supports 2, 4, 8, or 16 ranks and doubles the amount of gathered data each round. Each FP16 input row must fit in the 96 KiB communication buffer.
- When `PaddingB` is enabled, `ptrWB` must accommodate `layoutWB`. Keep the synchronization buffer `ptrSignal` separate from the data buffer.
