# AllToAllV GMM

[简体中文](../../../../zh/api/dgemm/kernel/alltoallv_gmm_v2.md)

> [Source](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllToAllV GMM kernel targets MoE models on Atlas A2 / Atlas A3. It gathers inputs according to the number of tokens each rank sends to local experts and multiplies them by the local weights in expert groups.

## Class Template Overview

[`AlltoallvGMMKernel`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L64) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L217) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class LocalCopyBlockEpilogue_,
    class RemoteCommBlockEpilogue_, class BlockEpilogueScheduler_>
class AlltoallvGMMKernel {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(
        Params const& params, Catlass::Arch::Resource<ArchTag> resource = Catlass::Arch::Resource<ArchTag>());
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `ElementGroupList_` | `class` | Type of a single count or offset in the expert group list. |
| `LocalCopyBlockEpilogue_` | `class` | Copies expert data on the local rank. |
| `RemoteCommBlockEpilogue_` | `class` | Transfers expert data across ranks. |
| `BlockEpilogueScheduler_` | `class` | Assigns postprocessing and transfer tasks to cores based on the distribution of experts and tokens. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

`resource` is the current core's `Catlass::Arch::Resource<ArchTag>` for on-core buffers and pipeline events.

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L164) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L148)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The three dimensions specify the matrix multiplication problem size M, N, and K. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `epSize` | `uint32_t` | Number of ranks in the expert parallel group. Together with the total expert count, it determines the number of experts per rank. |
| `expertNum` | `uint32_t` | Total number of experts in the expert parallel group. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Write address of the matrix multiplication result C. |
| `ptrTokenPerExpert` | `GM_ADDR` | Table of token counts routed from each rank to each expert. |
| `ptrWorkspace` | `GM_ADDR` | Reserve `maxOutputSize × K` elements of type `ElementA` for received data, followed by the table of prefix sums of expert counts. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_v2.hpp#L93)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `ptrWorkspace`, and `rankSize`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `ptrC` | `__gm__ ElementC*` | Write address of the matrix multiplication result C. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `EP` | `int32_t` | Number of expert parallel ranks in the exchange. Parameter conversion uses `rankSize`. |
| `expertPerRank` | `int32_t` | Number of experts assigned to each rank. |
| `maxOutputSize` | `uint32_t` | Maximum token row capacity, set to local M × RankSize. |
| `rank` | `uint32_t` | Zero-based index of the local rank in the communication group. |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | Table of token counts routed from each rank to each expert. |
| `symmetricPtr` | `GM_ADDR` | Base address of symmetric memory on each rank for exchanging expert shards and related metadata. |
| `ubMoveNum` | `int32_t` | Reserved UB transfer count. This path does not read it. |
| `localCopyParams` | `LocalCopyParams` | Transfer settings for local data copies. |
| `remoteCommParams` | `RemoteCommParams` | Communication block and tile settings for transfers across ranks. |
| `callback` | `Callback` | Callback that notifies the next processing stage when a group of experts finishes computation. |
| `syncInterval` | `int32_t` | Number of local experts that must finish before each callback. The final expert also triggers the callback. Must be positive and defaults to `INT_MAX` in the constructor. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object. The calling operator supplies `resource` for the current core.

```cpp
// Gather inputs for each expert by token count, then perform grouped matrix multiplication.
using Kernel = Catccos::DGemm::Kernel::AlltoallvGMMKernel<
    BlockMmad, BlockScheduler, ElementGroupList, LocalCopyBlock, RemoteCommBlock,
    BlockCommScheduler>;

Kernel op;
op(params, resource);
```

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h#L101)
- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README_en.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h#L127)
- [`dispatch_gmm`](../../../../../examples/dispatch_gmm/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm/alltoallv_gmm_v2_device.h#L120)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h#L166)

## Constraints

- `epSize` must be positive and divide `expertNum` evenly. Each rank handles `expertNum / epSize` experts.
- Allocate space in `ptrWorkspace` for `maxOutputSize × K` input elements followed by the expert prefix sums.
