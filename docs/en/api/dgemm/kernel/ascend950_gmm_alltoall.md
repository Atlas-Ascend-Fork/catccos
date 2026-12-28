# GMM AllToAll

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_gmm_alltoall.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

MoE down-projection on Ascend 950PR&950DT series products. AIC cores wait for the quantized SwiGLU results for each expert and perform grouped matrix multiplication. AIV cores write the results from UB back to the symmetric receive buffers on the source ranks for subsequent combination according to the routing information.

## Class Template Overview

[`Ascend950GmmAllToAllKernel`](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp#L103) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp#L215) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmadToUb_, class BlockScheduler_, class MetadataScheduler_, uint32_t ReadinessTileM_,
    uint32_t ReadinessTileN_, uint32_t UbCapacityBytes_ = Catlass::Arch::Ascend950::UB_SIZE,
    bool WorldBarrierAtEnd_ = true>
class Ascend950GmmAllToAllKernel {
public:
    using BlockMmadToUb = BlockMmadToUb_;
    using ArchTag = typename BlockMmadToUb::ArchTag;
    struct Params;

    template <int32_t CoreType = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params, Catlass::Arch::Resource<ArchTag> resource);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmadToUb_` | `class` | Multiplies matrices and writes the result to UB for subsequent vector processing. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `MetadataScheduler_` | `class` | Assigns tasks for counting tokens per expert, computing prefix sums, and locating destinations. |
| `ReadinessTileM_` | `uint32_t` | Row count of a SwiGLU output block. Determines the granularity of ready flags along M. |
| `ReadinessTileN_` | `uint32_t` | Column count of a SwiGLU output block. Used to count ready blocks along K in the subsequent matrix multiplication. |
| `UbCapacityBytes_` | `uint32_t = Catlass::Arch::Ascend950::UB_SIZE` | Available UB capacity in bytes. Defaults to the UB capacity of Ascend 950. |
| `WorldBarrierAtEnd_` | `bool = true` | When `true`, synchronizes all ranks before returning. |
| `CoreType` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

`resource` is the current core's `Catlass::Arch::Resource<ArchTag>` for on-core buffers and pipeline events.

The entry point takes `Params` and writes the outputs to the destination addresses listed below.

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_gmm_alltoall.hpp#L154)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `Catlass::GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The example passes `[M × TOPK, K, N / 2]`. M is the original token count per rank, K is the original hidden dimension, and N is the up-projection width. |
| `EP` | `int32_t` | Number of ranks exchanging data in the expert parallel group. |
| `expertPerRank` | `int32_t` | Number of experts assigned to each rank. |
| `maxOutputSize` | `uint32_t` | Row capacity of `M × TOPK × RankSize` in the example. The prefix sum table provides the actual row count for each expert. |
| `rank` | `uint32_t` | Zero-based index of the local rank in the communication group. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrTokenPerExpert` | `__gm__ int32_t*` | Token count table of shape `[RankSize, EP × expertPerRank]`, with one row per source rank and one column per global expert. |
| `ptrCumsumMM` | `__gm__ int32_t*` | Prefix sum table of shape `[EP, expertPerRank]` generated during up-projection. The last row gives the actual token count for each local expert. |
| `ptrA` | `__gm__ ElementA*` | MXFP8 input requantized after SwiGLU, grouped by local expert with N / 2 values per row. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Down-projection weights for each local expert. The example stores MXFP8 data of shape `[K, N / 2]` per expert. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrScaleA` | `__gm__ ElementScaleA*` | Address of the scales for the left operand A. |
| `ptrScaleB` | `__gm__ ElementScaleB*` | Address of the scales for weight matrix B. |
| `ptrWorkspace` | `GM_ADDR` | Workspace address for storing data offsets for each destination expert. |
| `ptrSwigluReady` | `__gm__ int32_t*` | Counters indexed by local expert. Matrix cores wait until the quantized SwiGLU results for all row and column blocks of the expert are ready. |
| `symmetricPtr` | `GM_ADDR` | Symmetric receive buffers on the source ranks. Down-projection results are written back at the destination row offsets for subsequent combination. |

### Public helpers in the same header

`CopyL0CToTargetUbTla`, `PackedTileCopyTlaToTargetUb` and `PackedMxTileCopyTlaToTargetUb` move L0C results, packed tiles and packed MX tiles into the target UB. The AIV path composes them through template parameters, so callers normally select them at compile time rather than creating runtime objects.

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object. The calling operator supplies `resource` for the current core.

```cpp
// Run the second expert matrix multiplication after SwiGLU and return the results.
using Kernel = Catccos::DGemm::Kernel::Ascend950GmmAllToAllKernel<
    DownBlockMmadToAiv1UB, Gmm2BlockScheduler, DownMetadataScheduler, kGmm1M0, kGmm1N0,
    kPhysicalUbBytes, kDownWorldBarrierAtEnd>;

Kernel op;
op(params, resource);
```

- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h#L199)

**Direct dependencies** · [Expert Ready Flag Layout](../../detail/ascend950_moe_ready.md)

## Constraints

- The down-projection output must be row-major. The combined size of the two alternating UB buffers must not exceed `UbCapacityBytes_`.
- Both `ReadinessTileM_` and `ReadinessTileN_` must be positive and match the block sizes used by the upstream producer to publish ready flags.
