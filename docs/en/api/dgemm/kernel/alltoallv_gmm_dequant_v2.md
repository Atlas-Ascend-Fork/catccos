# AllToAllV GMM Dequant

[简体中文](../../../../zh/api/dgemm/kernel/alltoallv_gmm_dequant_v2.md)

> [Source](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllToAllV GMM Dequant kernel targets MoE models on Atlas A2 / Atlas A3. It gathers inputs from all ranks according to each expert's token count, performs grouped matrix multiplication, and dequantizes the result for the subsequent activation.

## Class Template Overview

[`AlltoallvGmmDequantKernel`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp#L52) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp#L147) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class RemoteCommBlockEpilogue_,
    class BlockEpilogueScheduler_>
class AlltoallvGmmDequantKernel {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params, Catlass::Arch::Resource<ArchTag> resource);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `ElementGroupList_` | `class` | Type of a single count or offset in the expert group list. |
| `RemoteCommBlockEpilogue_` | `class` | Transfers expert data across ranks. |
| `BlockEpilogueScheduler_` | `class` | Assigns postprocessing and transfer tasks to cores based on the distribution of experts and tokens. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

`resource` is the current core's `Catlass::Arch::Resource<ArchTag>` for on-core buffers and pipeline events.

The entry point takes `Params` and writes the outputs to the destination addresses listed below.

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/alltoallv_gmm_dequant_v2.hpp#L83)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The three dimensions specify the matrix multiplication problem size M, N, and K. |
| `EP` | `int32_t` | Number of ranks exchanging data in the expert parallel group. |
| `expertPerRank` | `int32_t` | Number of experts assigned to each rank. |
| `rank` | `uint32_t` | Zero-based index of the local rank in the communication group. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `ptrC` | `__gm__ ElementC*` | Write address of the matrix multiplication result C. |
| `ptrScale` | `__gm__ ElementScale*` | Address of the weight dequantization scales. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutScale` | `LayoutScale` | Shape and strides of the dequantization scales for computing block offsets. |
| `ptrPerTokenScale` | `GM_ADDR` | Address of the per-token dequantization scales. |
| `ptrTokenPerExpert` | `GM_ADDR` | Table of token counts routed from each rank to each expert. |
| `ptrCumsumMM` | `GM_ADDR` | Address of the prefix sums of expert token counts for locating the row range of each group. |
| `symmetricPtr` | `GM_ADDR` | Base address of symmetric memory on each rank for exchanging expert shards and related metadata. |
| `remoteCommParams` | `RemoteCommParams` | Communication block and tile settings for transfers across ranks. |
| `callback` | `Callback` | Callback that notifies the next processing stage when a group of experts finishes computation. |
| `syncInterval` | `int32_t` | Number of local experts that must finish before each callback. The final expert also triggers the callback. Must be positive and defaults to `INT_MAX` in the constructor. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object. The calling operator supplies `resource` for the current core.

```cpp
// Compute grouped products after expert dispatch and dequantize the results.
using Kernel = Catccos::DGemm::Kernel::AlltoallvGmmDequantKernel<
    BlockMmad, BlockScheduler, ElementGroupList, RemoteCommBlock, BlockCommScheduler>;

Kernel op;
op(params, resource);
```

- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README_en.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h#L161)

## Constraints

- `syncInterval` must be positive. Provide writable space at `ptrCumsumMM` for the prefix sums of expert token counts.
- Weight scales must follow the order of the expert weights. Per-token scales must follow the routed token order.
