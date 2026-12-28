# Quant AllToAll

[简体中文](../../../../zh/api/comm/kernel/quant_alltoall.md)

> [Source](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

The Quant AllToAll kernel for Ascend 950PR&950DT series products splits the flattened local input evenly among destination ranks, quantizes each shard with the corresponding destination's scale, and concatenates the received shards in source rank order.

## Class Template Overview

[`QuantAllToAll`](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L48) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L128) is specialized by core type. Only AIV cores perform work.

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockQuant_, class BlockAllToAll_, class BlockQuantScheduler_, class BlockAllToAllScheduler_,
    uint32_t WORKSPACE_STAGES_>
class QuantAllToAll {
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
| `BlockAllToAll_` | `class` | Exchanges shards between ranks by sending the current block to its destination. |
| `BlockQuantScheduler_` | `class` | Determines the quantization blocks assigned to each core and the valid range within each block. |
| `BlockAllToAllScheduler_` | `class` | Assigns AllToAll transfers by rank and shard position. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The entry point takes `Params` and writes the outputs to the destination addresses listed below.

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L75)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The input flattens to `S = m × n × k` elements, divided equally among destinations. S must be divisible by RankSize. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `magic` | `uint32_t` | Flag ID for this operation. Multiplying it by `FLAG_MAGIC_STRIDE` gives the initial synchronization flag value. |
| `commInterval` | `uint32_t` | Reserved communication interval field. This path does not use it to divide the work into rounds. |
| `ptrInput` | `__gm__ ElementInput*` | Base address of the input tensor before quantization. |
| `layoutInput` | `LayoutInput` | Shape and strides of the input tensor for computing block offsets. |
| `ptrScales` | `__gm__ ElementScale*` | Array of RankSize quantization multipliers. The shard for destination j uses `ptrScales[j]`. |
| `ptrOutput` | `__gm__ ElementOutput*` | Output concatenated by source rank. Each source contributes `S / RankSize` quantized values for a total of S elements. |
| `layoutOutput` | `LayoutOutput` | Shape and strides of the output tensor for computing block offsets. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `buff` | `__gm__ ElementOutput**` | Communication buffers indexed by rank for quantized data and synchronization flags. |
| `anotherBuff` | `__gm__ ElementOutput**` | Second set of communication buffers. The kernel clears the ready and release flags in the local buffers at the end. |
| `allToAllParams` | `typename BlockAllToAll::Params` | Communication block settings for exchanging shards by destination rank. |
| `quantParams` | `QuantCommParams` | Quantization scheduler settings. This kernel does not read the field directly. |
| `commParams` | `AllToAllCommParams` | Communication scheduler settings. This kernel does not read the field directly. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Apply destination-specific scales and exchange equal-sized quantized shards.
using Kernel = Catccos::Comm::Kernel::QuantAllToAll<
    BlockQuant, BlockAllToAll, QuantScheduler, AllToAllScheduler, KERNEL_WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_quant_alltoall`](../../../../../examples/ascend950_quant_alltoall/README_en.md) · [`quant_alltoall_device.h`](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h#L99)

**Direct dependencies** · [Cross-Rank Flag Access](../../arch/cross_rank_sync.md) · [Per-Tensor Quantization](../../epilogue/block/block_epilogue_per_tensor_quant.md) · [Remote Block Transfers](../block/comm_block_remote_copy.md)

## Constraints

- `S = m × n × k` must be divisible by RankSize. Each rank outputs S quantized values.
- `ptrScales` must provide at least RankSize values in destination rank order.
