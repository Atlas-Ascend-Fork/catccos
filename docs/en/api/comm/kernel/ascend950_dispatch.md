# Dispatch

[简体中文](../../../../zh/api/comm/kernel/ascend950_dispatch.md)

> [Source](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

MoE dispatch on Ascend 950PR&950DT series products. The example uses this template when `M ≥ 512`. It reorders quantized tokens by destination rank in a staging buffer, then sends them in blocks to each rank's receive buffer.

## Class Template Overview

The template provides `CanImplement(Params const&)` to validate the communication block, routing tables, UB capacity and RankSize before launch.

[`Ascend950Dispatch`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L59) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L192) is specialized by core type. Only AIV cores perform work.

```cpp
namespace Catccos::Comm::Kernel {

template <
    class BlockDispatch_, class BlockCommScheduler_ = Block::BlockCommSchedulerDispatch,
    class BlockQuantize_ = Block::BlockQuantizeBf16Int8>
class Ascend950Dispatch {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::Comm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockDispatch_` | `class` | Groups tokens by destination rank and sends contiguous blocks to each rank's receive buffer. |
| `BlockCommScheduler_` | `class = Block::BlockCommSchedulerDispatch` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `BlockQuantize_` | `class = Block::BlockQuantizeBf16Int8` | Quantizes tokens before dispatch and produces the quantized data and scale factors. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L141) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L102)

| Field | Type and Default | Description |
| --- | --- | --- |
| `gemmShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The example passes `[M, 1, H]`, where M is the local input token count and H is the hidden dimension of each row. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. The example passes `[commBlockM, H]`, where H is the hidden dimension of each token. |
| `rankIdx` | `uint32_t = {0}` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t = {0}` | Total number of ranks participating in this operation (RankSize). |
| `groupSize` | `uint32_t = {1}` | Number of ranks per communication group. Used to determine whether a peer belongs to the local group. |
| `commInterval` | `uint32_t = {1}` | Number of communication blocks each worker core processes per round. Determines how many token rows the round covers. |
| `numTopk` | `uint32_t = {0}` | Number of experts selected per token. |
| `numExperts` | `uint32_t = {0}` | Total number of experts in the routing table. |
| `numOutputTokens` | `uint32_t = {0}` | Row capacity of the local output buffer. The entry in the last row of the prefix sum table and the local rank's column gives the actual receive count. |
| `hasTopkWeights` | `bool = {false}` | Whether to send top-k routing weights with the tokens. |
| `ptrX` | `GM_ADDR = {nullptr}` | Address of the local input token matrix to dispatch. |
| `ptrTopkIdx` | `GM_ADDR = {nullptr}` | Table of top-k expert IDs for each token. |
| `ptrTopkWeights` | `GM_ADDR = {nullptr}` | Top-k routing weights per token, used when `hasTopkWeights` is set. |
| `ptrNumTokensPerRank` | `GM_ADDR = {nullptr}` | Array of RankSize send counts. A token routed to multiple experts on one rank counts only once for that rank. |
| `ptrIsTokenInRank` | `GM_ADDR = {nullptr}` | Table indicating whether to send each token to each destination rank. |
| `ptrRankPrefixMatrix` | `GM_ADDR = {nullptr}` | Prefix sum table of shape `[RankSize, RankSize]`. Entry `[s, d]` counts all rows sent by sources 0 through s to destination d. |
| `ptrSymmetric` | `GM_ADDR = {nullptr}` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `symmetricRecvXOffset` | `uint64_t = {0}` | Byte offset of token data in the receive buffer from the symmetric memory base. |
| `symmetricRecvTopkIdxOffset` | `uint64_t = {0}` | Byte offset of top-k expert IDs in the receive buffer from the symmetric memory base. |
| `symmetricRecvTopkWeightsOffset` | `uint64_t = {0}` | Byte offset of top-k weights in the receive buffer from the symmetric memory base. |
| `symmetricRecvSrcIdxOffset` | `uint64_t = {0}` | Byte offset of source token indices in the receive buffer from the symmetric memory base. |
| `symmetricStageXOffset` | `uint64_t = {0}` | Byte offset of token data in the staging buffer from the symmetric memory base. |
| `symmetricStageTopkIdxOffset` | `uint64_t = {0}` | Byte offset of top-k expert IDs in the staging buffer from the symmetric memory base. |
| `symmetricStageTopkWeightsOffset` | `uint64_t = {0}` | Byte offset of top-k weights in the staging buffer from the symmetric memory base. |
| `symmetricStageSrcIdxOffset` | `uint64_t = {0}` | Byte offset of source token indices in the staging buffer from the symmetric memory base. |
| `ptrRecvX` | `GM_ADDR = {nullptr}` | Address of token data after the destination rank receives and reorders it. |
| `ptrRecvTopkIdx` | `GM_ADDR = {nullptr}` | Local expert IDs after reception. Slots for experts on other ranks contain −1. |
| `ptrRecvTopkWeights` | `GM_ADDR = {nullptr}` | When weights are enabled, slots for local experts retain their routing weights and all other slots contain 0. |
| `ptrRecvSrcIdx` | `GM_ADDR = {nullptr}` | Row index of each received token in the source rank's input. The prefix sum table identifies the source rank. |
| `ptrQuantX` | `GM_ADDR = {nullptr}` | Address of the token data quantized before dispatch. |
| `ptrQuantScales` | `GM_ADDR = {nullptr}` | Address of the per-token scales generated during quantization before dispatch. |
| `symmetricStageScalesOffset` | `uint64_t = {0}` | Byte offset of quantization scales in the staging buffer from the symmetric memory base. |
| `symmetricRecvScalesOffset` | `uint64_t = {0}` | Byte offset of quantization scales in the receive buffer from the symmetric memory base. |
| `ptrRecvScales` | `GM_ADDR = {nullptr}` | Dequantization scale for each received token, one per row of `ptrRecvX`. |

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/ascend950_dispatch.hpp#L82)

Fields with matching names and types have the same meaning as in the table above. These include `commInterval`, `numTopk`, `numExperts`, `numOutputTokens`, `hasTopkWeights`, `ptrQuantX`, and `ptrQuantScales`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | Constructed from `gemmShape`, the rank count, the local rank index, send counts by destination, and the prefix sum table across ranks. |
| `ptrX` | `__gm__ InputElement* = {nullptr}` | Address of the local input token matrix to dispatch. |
| `ptrTopkIdx` | `__gm__ ElementTopkIdx* = {nullptr}` | Table of top-k expert IDs for each token. |
| `ptrTopkWeights` | `__gm__ ElementTopkW* = {nullptr}` | Top-k routing weights per token, used when `hasTopkWeights` is set. |
| `ptrIsTokenInRank` | `__gm__ uint8_t* = {nullptr}` | Table indicating whether to send each token to each destination rank. |
| `blockDispatchParams` | `BlockDispatchParams = {}` | Routing data, rank indices, symmetric memory offsets, and receive addresses used by the dispatch block. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Reorder quantized tokens by destination rank and send each block to its receive buffer.
using Kernel = Catccos::Comm::Kernel::Ascend950Dispatch<
    BlockDispatch, BlockCommScheduler, BlockQuantize>;

Kernel op;
op(params);
```

- [`ascend950_dispatch`](../../../../../examples/ascend950_dispatch/README_en.md) · [`ascend950_dispatch_device.h`](../../../../../examples/ascend950_dispatch/ascend950_dispatch_device.h#L46)

**Direct dependencies** · [Token Dispatch by Route](../block/comm_block_dispatch.md) · [Dispatch Scheduling](../block/comm_block_scheduler_dispatch.md) · [BF16 Row Quantization](../block/block_quantize.md)

## Constraints

- `M`, `H`, and `commInterval` must be positive. `BlockDispatch::MAX_RANKS` limits the rank count, and `BlockDispatch::MAX_TOPK` limits the number of routes per token.
- For top-k routing, the total expert count must be positive and divisible by RankSize. When supplying weights, set `numTopk` to a positive value.
- The quantization component must support the hidden dimension H. Provide buffers for INT8 data, FP32 scales, and received scales.
