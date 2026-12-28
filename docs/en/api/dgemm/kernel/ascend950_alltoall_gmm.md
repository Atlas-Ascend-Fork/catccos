# AllToAll GMM

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_alltoall_gmm.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

MoE up-projection on Ascend 950PR&950DT series products. AIV cores read packed MXFP8 tokens and scales from each source and reorder them by local expert. AIC cores wait for dispatch to finish for each expert, compute the up-projection, and pass the result to SwiGLU.

## Class Template Overview

[`Ascend950AllToAllGmmKernel`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp#L55) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp#L189) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmadToUb_, class BlockScheduler_, class LocalCopyBlockEpilogue_, class RemoteCommBlockEpilogue_,
    class BlockEpilogueScheduler_, class ElementDispatch_ = typename BlockMmadToUb_::ElementA>
class Ascend950AllToAllGmmKernel {
public:
    using BlockMmadToUb = BlockMmadToUb_;
    using ArchTag = typename BlockMmadToUb::ArchTag;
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
| `BlockMmadToUb_` | `class` | Multiplies matrices and writes the result to UB for subsequent vector processing. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `LocalCopyBlockEpilogue_` | `class` | Defines the local copy parameter type. The current packed data path transfers data directly on AIV cores. |
| `RemoteCommBlockEpilogue_` | `class` | Defines the cross-rank copy parameter type. This path reads packed data from peers using symmetric memory addresses. |
| `BlockEpilogueScheduler_` | `class` | Computes prefix sums across source ranks for each local expert from the expert counts on each rank. |
| `ElementDispatch_` | `class = typename BlockMmadToUb_::ElementA` | Element type of input tokens for dispatch. Defaults to the element type of the left operand in matrix multiplication. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

`resource` is the current core's `Catlass::Arch::Resource<ArchTag>` for on-core buffers and pipeline events.

The entry point takes `Params`. Matrix cores write up-projection results to UB and synchronize with the SwiGLU consumer through callbacks.

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_gmm.hpp#L101)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The example passes `[M × TOPK, N, K]`. M is the original token count per rank, N is the up-projection width, and K is the input width. |
| `ptrA` | `__gm__ ElementDispatch*` | Reserved dispatch input address. The current packed data path reads from `symmetricPtr`. Matrix cores read the reordered data from `ptrQuantA`. |
| `ptrB` | `__gm__ ElementB*` | Up-projection weights for each local expert. The example stores MXFP8 data of shape `[N, K]` per expert. |
| `ptrQuantA` | `__gm__ ElementA*` | Address of the received and reordered quantized left operand for local expert matrix multiplication. |
| `ptrScaleA` | `__gm__ ElementScaleA*` | Scales for A unpacked from each source's rows and written in the same order as `ptrQuantA`. |
| `ptrScaleB` | `__gm__ ElementScaleB*` | Address of the scales for weight matrix B. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrWorkspace` | `GM_ADDR` | Prefix sum table of shape `[EP, expertPerRank]`. Each column accumulates counts across source ranks. The last row gives the total row count for each local expert. |
| `ptrDispatchReady` | `__gm__ int32_t*` | One dispatch completion counter per local expert, spaced 64 bytes apart. Matrix cores can read an expert's data once all transfer cores assigned to it have finished writing. |
| `ptrSwigluReady` | `__gm__ int32_t*` | Reserved address for SwiGLU ready flags. This path does not read it directly. |
| `EP` | `int32_t` | Number of ranks exchanging data in the expert parallel group. |
| `expertPerRank` | `int32_t` | Number of experts assigned to each rank. |
| `maxOutputSize` | `uint32_t` | Row capacity of `M × TOPK × RankSize` in the example. The prefix sum table provides the actual row count for each expert. |
| `rank` | `uint32_t` | Zero-based index of the local rank in the communication group. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | Token count table of shape `[RankSize, EP × expertPerRank]`, with one row per source rank and one column per global expert. |
| `symmetricPtr` | `GM_ADDR` | Symmetric input buffer ordered by global expert. Each row contains quantized tokens followed by scales, with the row end aligned to 32 bytes. |
| `localCopyParams` | `LocalCopyParams` | Local transfer settings. The current packed data path does not read them directly. |
| `remoteCommParams` | `RemoteCommParams` | Cross-rank transfer settings. The current packed data path determines the transfer range from the actual row width and the row count per worker core. |
| `waitUbFreeCallback` | `Callback` | Callback that waits for the previous batch of results to be consumed before a compute core writes to UB. |
| `notifyUbReadyCallback` | `Callback` | Callback that notifies consumers when the results in UB are ready to read. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object. The calling operator supplies `resource` for the current core.

```cpp
// Run the first expert matrix multiplication between dispatch and SwiGLU.
using Kernel = Catccos::DGemm::Kernel::Ascend950AllToAllGmmKernel<
    Gmm1BlockMmadToUB, Gmm1BlockScheduler, UpLocalCopyBlock, UpRemoteCommBlock, UpCommScheduler,
    ElementDispatch>;

Kernel op;
op(params, resource);
```

- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h#L163)

**Direct dependencies** · [Expert Ready Flag Layout](../../detail/ascend950_moe_ready.md) · [MX Group Quantization](../../comm/block/comm_block_mx_quant.md)

## Constraints

- `BlockMmadToUb_` must support MX matrix multiplication. The combined size of the gate and up-projection output buffers must fit in 256 KiB of UB.
- Space dispatch and SwiGLU ready flags 64 bytes apart. Callbacks must follow the UB reuse order of the upstream and downstream stages.
