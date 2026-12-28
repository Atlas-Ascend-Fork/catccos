# MX Quant AllGather

[简体中文](../../../../zh/api/comm/kernel/mx_quant_allgather.md)

> [Source](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

The MX Quant AllGather kernel for Ascend 950PR&950DT series products performs MX quantization in groups on the local rank, then gathers the quantized data and group scales separately. Every rank receives data from all sources.

## Class Template Overview

[`MxQuantAllGather`](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp#L50) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp#L122) is specialized by core type. Only AIV cores perform work.

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockMxQuant_, class BlockAllGather_, class BlockScaleGather_, class BlockMxQuantScheduler_,
    class BlockAllGatherScheduler_, uint32_t WORKSPACE_STAGES_>
class MxQuantAllGather {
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
| `BlockMxQuant_` | `class` | Quantizes data in MX groups and produces low-precision values and their scales. |
| `BlockAllGather_` | `class` | Runs AllGather to collect data blocks by source rank. |
| `BlockScaleGather_` | `class` | Gathers scales for the MX-quantized blocks. |
| `BlockMxQuantScheduler_` | `class` | Assigns MX quantization tasks to cores and determines the input position for each block. |
| `BlockAllGatherScheduler_` | `class` | Selects the peers and data blocks for AllGather. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The entry point takes `Params` and writes the outputs to the destination addresses listed below.

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/mx_quant_allgather.hpp#L79)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The local input has shape `[m, n]`. The value of n must be a multiple of 32. This path ignores k. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Reserved communication interval field. This path does not use it to divide the work into rounds. |
| `ptrInput` | `__gm__ ElementInput*` | Base address of the input tensor before quantization. |
| `layoutInput` | `LayoutInput` | Input layout field. This path constructs a block layout for m contiguous rows of n elements each. |
| `ptrOutput` | `__gm__ ElementOutput*` | Quantized data concatenated by source rank, with logical shape `[RankSize × m, n]`. FP4 packs two values per byte. |
| `layoutOutput` | `LayoutOutput` | Output layout field. This path constructs block layouts from the packed column count for quantized data and the scale count per row for scales. |
| `ptrMxScale` | `__gm__ ElementScale*` | E8M0 scales concatenated in the same row order, with shape `[RankSize × m, n/32]`. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `AllGatherParams` | `typename BlockAllGather::Params` | AllGather transfer settings for the quantized data, including the communication block and tile configuration. |
| `ScaleGatherParams` | `typename BlockScaleGather::Params` | AllGather transfer settings for the MX scales. |
| `quantParams` | `QuantCommParams` | Quantization scheduler settings. This kernel does not read the field directly. |
| `commParams` | `AllGatherCommParams` | Communication scheduler settings. This kernel does not read the field directly. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Run MX quantization and both AllGather operations on AIV cores.
using Kernel = Catccos::Comm::Kernel::MxQuantAllGather<
    BlockMxQuant, BlockAllGather, BlockScaleGather, QuantScheduler, AllToAllScheduler,
    KERNEL_WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_mx_quant_allgather`](../../../../../examples/ascend950_mx_quant_allgather/README_en.md) · [`mx_quant_allgather_device.h`](../../../../../examples/ascend950_mx_quant_allgather/mx_quant_allgather_device.h#L87)

**Direct dependencies** · [Cross-Rank Flag Access](../../arch/cross_rank_sync.md) · [MX Group Quantization](../block/comm_block_mx_quant.md) · [Remote Block Transfers](../block/comm_block_remote_copy.md)

## Constraints

- The input column count `n` must be a multiple of 32. Allocate `ptrOutput` for `[RankSize × m, n]` values. FP4 packs two values per byte.
- Allocate a separate scale buffer at `ptrMxScale` with one scale per 32 values.
