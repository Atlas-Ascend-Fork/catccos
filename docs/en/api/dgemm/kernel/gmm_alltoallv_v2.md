# GMM AllToAllV

[简体中文](../../../../zh/api/dgemm/kernel/gmm_alltoallv_v2.md)

> [Source](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This GMM AllToAllV kernel targets MoE models on Atlas A2 / Atlas A3. It performs grouped matrix multiplication by local expert and returns each group's results to the destinations according to their respective token counts. The kernel can copy the received results from symmetric memory to the local output.

## Class Template Overview

[`GMMAlltoallvKernel`](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp#L66) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp#L166) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class LocalCopyBlockEpilogue_,
    class RemoteCommBlockEpilogue_, class BlockEpilogueScheduler_>
class GMMAlltoallvKernel {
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
| `LocalCopyBlockEpilogue_` | `class` | Copies expert data on the local rank. |
| `RemoteCommBlockEpilogue_` | `class` | Transfers expert data across ranks. |
| `BlockEpilogueScheduler_` | `class` | Assigns postprocessing and transfer tasks to cores based on the distribution of experts and tokens. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

`resource` is the current core's `Catlass::Arch::Resource<ArchTag>` for on-core buffers and pipeline events.

The entry point takes `Params` and writes the outputs to the destination addresses listed below.

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/gmm_alltoallv_v2.hpp#L93)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The three dimensions specify the matrix multiplication problem size M, N, and K. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `ptrC` | `__gm__ ElementC*` | Optional local output address. If non-null, the kernel copies the `[M, N]` result from the symmetric receive buffer after all ranks synchronize. Otherwise, the result stays in symmetric memory. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `ptrWorkspace` | `GM_ADDR` | Reserve `maxOutputSize × N` elements of type `ElementC` for local products, followed by the table of prefix sums of expert counts. |
| `EP` | `int32_t` | Number of ranks exchanging data in the expert parallel group. |
| `expertPerRank` | `int32_t` | Number of experts assigned to each rank. |
| `maxOutputSize` | `uint32_t` | Maximum number of rows reserved for variable-length expert data. Used to compute offsets of workspace regions. |
| `rank` | `uint32_t` | Zero-based index of the local rank in the communication group. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | Table of token counts routed from each rank to each expert. |
| `symmetricPtr` | `GM_ADDR` | Base address of symmetric memory on each rank for exchanging expert shards and related metadata. |
| `ubMoveNum` | `int32_t` | Reserved UB transfer count. This path does not read it. |
| `localCopyParams` | `LocalCopyParams` | Transfer settings for local data copies. |
| `remoteCommParams` | `RemoteCommParams` | Communication block and tile settings for transfers across ranks. |
| `callback` | `Callback` | Callback that waits for upstream data before processing the next group of experts. |
| `syncInterval` | `int32_t` | Calls the callback when the local expert ID is a multiple of this value, including ID 0. Must be positive and defaults to `INT_MAX` in the constructor. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object. The calling operator supplies `resource` for the current core.

```cpp
// Return each rank's required token count after expert computation.
using Kernel = Catccos::DGemm::Kernel::GMMAlltoallvKernel<
    BlockMmad, BlockScheduler, ElementGroupList, DownLocalCopyBlock, DownRemoteCommBlock,
    DownCommScheduler>;

Kernel op;
op(params, resource);
```

- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README_en.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h#L170)
- [`gmm_alltoallv_v2`](../../../../../examples/gmm_alltoallv_v2/README_en.md) · [`gmm_alltoallv_v2_device.h`](../../../../../examples/gmm_alltoallv_v2/gmm_alltoallv_v2_device.h#L114)

## Constraints

- Allocate space in `ptrWorkspace` for `maxOutputSize × N` result elements followed by the prefix sums.
- If `ptrC` is non-null, reserve space for a local copy of `[M, N]` elements. Pass a null pointer to keep the result in symmetric memory.
