# AllToAllV Grouped MatMul

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_alltoallv_grouped_matmul.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllToAllV Grouped MatMul kernel targets MoE models on Ascend 950PR&950DT series products. It receives tokens from all ranks according to expert routing, waits for the current block to become ready, and performs local grouped matrix multiplication. It writes C by expert and source rank.

## Class Template Overview

[`Ascend950AllToAllVGroupedMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp#L32) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp#L185) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class ProblemShape_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_, Comm::Tile::PeerProgressMode ProgressMode = Comm::Tile::DEFAULT_PEER_PROGRESS>
class Ascend950AllToAllVGroupedMatmul {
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
| `ProblemShape_` | `class` | Describes the grouped matrix multiplication dimensions, expert distribution, and token counts per rank. |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `ProgressMode` | `Comm::Tile::PeerProgressMode = Comm::Tile::DEFAULT_PEER_PROGRESS` | Defaults to `RemoteAtomic`, which atomically increments progress on the peer. Setting `CATCCOS_ALLTOALLV_REMOTE_ATOMIC` to 0 changes the default to `LocalPublish`, which updates local progress for peers to read. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp#L130) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp#L113)

| Field | Type and Default | Description |
| --- | --- | --- |
| `gemmShape` | `Catlass::GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Local matrix multiplication dimensions M, N, and K. Expert grouping information is supplied separately. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `epSize` | `uint32_t` | Number of ranks in the expert parallel group. Together with the total expert count, it determines the number of experts per rank. |
| `expertNum` | `uint32_t` | Total number of experts in the expert parallel group. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Results for local experts, grouped by local expert and ordered by source rank within each group. |
| `ptrLocalTokensPerExpert` | `GM_ADDR` | Number of tokens sent by the local rank to each global expert, ordered by expert ID. Determines the row offsets of input shards. |
| `ptrGlobalTokensPerLocalExpert` | `GM_ADDR` | Token counts received by local experts from each source. The first dimension indexes source ranks and the second indexes local experts. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory for communication data. All ranks use the same offsets. |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp#L70)

Fields with matching names and types have the same meaning as in the table above. These include `commInterval` and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | Grouped problem constructed from the matrix shape, rank index, expert count, and table of token counts per rank. |
| `ptrA` | `__gm__ ElementA*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Results for local experts, grouped by local expert and ordered by source rank within each group. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutTagA` | `LayoutTagA` | Layout tag for matrix A used to construct tensor views and locate shards. |
| `layoutTagB` | `LayoutTagB` | Layout tag for matrix B used to construct tensor views and locate shards. |
| `syncMmadFinish` | `GM_ADDR` | Flag buffer recording matrix multiplication progress to coordinate computation and communication. |
| `syncCommFinish` | `GM_ADDR` | Flag buffer recording communication progress so that waiting cores can check whether the current data block is ready. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Track receive progress by block and start matrix multiplication by expert.
using Kernel = Catccos::DGemm::Kernel::Ascend950AllToAllVGroupedMatmul<
    ProblemShape, BlockMmad, BlockComm, BlockMmadScheduler, BlockScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_alltoallv_grouped_matmul`](../../../../../examples/ascend950_alltoallv_grouped_matmul/README_en.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h#L92)

**Direct dependencies** · [Per-Rank Progress Synchronization](../../comm/tile/tile_peer_progress.md) · [Distributed Row-Major Layout](../../layout/dist_matrix.md)

## Constraints

- `epSize` must be positive and divide `expertNum` evenly. The local send counts must agree with the corresponding receive counts for tokens sent by all ranks to local experts.
- Allocate at least `REQUIRED_SYMMETRIC_BYTES` of symmetric memory. Use the same `ProgressMode` on all ranks. Verify link support before selecting remote atomic addition.
