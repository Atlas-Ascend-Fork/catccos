# Quant AllGather

[简体中文](../../../../zh/api/comm/kernel/quant_allgather.md)

> [Source](../../../../../include/catccos/comm/kernel/quant_allgather.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

The Quant AllGather kernel for Ascend 950PR&950DT series products quantizes the entire local input using a single scale and concatenates the quantized results in source rank order.

## Class Template Overview

[`QuantAllGather`](../../../../../include/catccos/comm/kernel/quant_allgather.hpp#L49) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/comm/kernel/quant_allgather.hpp#L139) is specialized by core type. Only AIV cores perform work.

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockQuant_, class BlockAllGather_, class BlockQuantScheduler_, class BlockAllGatherScheduler_,
    uint32_t WORKSPACE_STAGES_>
class QuantAllGather {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::Comm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockQuant_` | `class` | Quantizes input blocks and produces low-precision data for communication. |
| `BlockAllGather_` | `class` | Runs AllGather to collect data blocks by source rank. |
| `BlockQuantScheduler_` | `class` | Determines the quantization blocks assigned to each core and the valid range within each block. |
| `BlockAllGatherScheduler_` | `class` | Selects the peers and data blocks for AllGather. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The entry point takes `Params` and writes the outputs to the destination addresses listed below.

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/quant_allgather.hpp#L79)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The input flattens to `S = m × n × k` elements. Each rank contributes all S elements. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `magic` | `uint32_t` | Flag ID for this operation. Multiplying it by `FLAG_MAGIC_STRIDE` gives the initial synchronization flag value. |
| `commInterval` | `uint32_t` | Reserved communication interval field. This path does not use it to divide the work into rounds. |
| `ptrInput` | `__gm__ ElementInput*` | Base address of the input tensor before quantization. |
| `layoutInput` | `LayoutInput` | Shape and strides of the input tensor for computing block offsets. |
| `ptrScales` | `__gm__ ElementScale*` | Quantization multiplier shared by all input elements, read from `ptrScales[0]`. |
| `ptrOutput` | `__gm__ ElementOutput*` | Output of `RankSize × S` quantized values concatenated by source rank. |
| `layoutOutput` | `LayoutOutput` | Shape and strides of the output tensor for computing block offsets. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `buff` | `__gm__ ElementOutput*[MAX_PEER_RANKS]` | Communication buffers indexed by rank for quantized data and synchronization flags. |
| `anotherBuff` | `__gm__ ElementOutput*[MAX_PEER_RANKS]` | Second set of communication buffers. The kernel clears the ready and release flags in the local buffers at the end. |
| `AllGatherParams` | `typename BlockAllGather::Params` | AllGather transfer settings for the quantized data, including the communication block and tile configuration. |
| `quantParams` | `QuantCommParams` | Quantization scheduler settings. This kernel does not read the field directly. |
| `commParams` | `AllGatherCommParams` | Communication scheduler settings. This kernel does not read the field directly. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Gather quantized data from every rank into the local output.
using Kernel = Catccos::Comm::Kernel::QuantAllGather<
    BlockQuant, BlockAllToAll, QuantScheduler, AllToAllScheduler, KERNEL_WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_quant_allgather`](../../../../../examples/ascend950_quant_allgather/README_en.md) · [`quant_allgather_device.h`](../../../../../examples/ascend950_quant_allgather/quant_allgather_device.h#L99)

**Direct dependencies** · [Cross-Rank Flag Access](../../arch/cross_rank_sync.md) · [Per-Tensor Quantization](../../epilogue/block/block_epilogue_per_tensor_quant.md) · [Remote Block Transfers](../block/comm_block_remote_copy.md)

## Constraints

- `ptrScales[0]` must be readable. With `S = m × n × k` input elements per rank, the output buffer must hold at least `RankSize × S` quantized values.
- `rankSize` must not exceed `MAX_PEER_RANKS` (128). Both `buff` and `anotherBuff` must provide valid addresses for every rank.
