# QuantMatmul AllToAll

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_quant_matmul_alltoall.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

QuantMatmul AllToAll on Ascend 950PR&950DT series products. Each rank multiplies its local inputs, splits the result evenly along N, and concatenates the received blocks along M in source rank order. Each round processes up to `commInterval × L1_TILE_M` rows.

[View the two-rank data layout and pipeline rounds](../../../design/pipeline.md)

## Class Template Overview

[`QuantMatmulAllToAll`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L361) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L501) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockMmadScheduler_, class BlockComm_, class CommScheduler_, bool IsQuantized_>
class QuantMatmulAllToAll {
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
| `BlockMmad_` | `class` | Computes the column blocks for each destination. Writes the local block directly to Y and the other blocks to the current send slot. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication tasks to AIC cores for the current window along M. |
| `BlockComm_` | `class` | Writes remote column blocks from the send slot to Y on the destination rank using UDMA PUT within a group or RDMA PUT between groups. |
| `CommScheduler_` | `class` | Assigns one AIV core per destination and selects the transfer method. The local destination needs no transfer. |
| `IsQuantized_` | `bool` | Set to `true` for MX matrix multiplication with group scales or `false` for the BF16 path. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Symmetric-layout helper

`QuantMatmulAllToAll::SymLayout` computes the symmetric-memory layout on the host. `SlotCount` is the slot count, `TxBytes` is the transmit-region size, `YBytes` is the output-region size, `ReadyBytes` is the ready-marker size, `ProdPeerDoneBytes` is the AIC production-progress size, and `TotalBytes` returns the complete capacity.

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L449) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L401)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Local input row count M, output column count N before partitioning, and shared matrix multiplication dimension K. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ranksPerNode` | `uint32_t` | Number of devices per node, used to identify peers on the same host and peers on other hosts. Must match the compile-time communication group size. |
| `aicNum` | `uint32_t` | Number of AIC cores performing matrix multiplication. Determines how much producer progress each peer shard must wait for. |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. A window holds up to commInterval × L1_TILE_M rows. |
| `laneNum` | `uint32_t` | Number of data QPs per network peer, from 1 to 4. Must match the communication initialization settings. |
| `epoch` | `uint32_t` | ID shared by all ranks for one invocation. Together with the absolute round number, it identifies the data in the current send slot. |
| `ptrA` | `GM_ADDR` | Address of the local left operand A of logical shape M × K. |
| `ptrB` | `GM_ADDR` | Local address of weight matrix B of logical shape K × N. |
| `ptrAScale` | `GM_ADDR` | Used only by the MX path. Each group of 32 values along K in a row of A shares a scale. |
| `ptrBScale` | `GM_ADDR` | Used only by the MX path. Each group of 32 values along K in a column of B shares a scale. |
| `ptrY` | `GM_ADDR` | Output address field. Conversion to `Params` recomputes the actual address from `ptrSymmetric` and the send slot size. |
| `ptrSymmetric` | `GM_ADDR` | Base address of symmetric memory containing, in order, send slots, output Y, ready flags, and producer progress for each compute core. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L418)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `ranksPerNode`, `aicNum`, `laneNum`, and `epoch`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `h` | `uint32_t` | Maximum number of rows sent per round, equal to commInterval × L1_TILE_M. |
| `targetOrder` | `uint32_t[SymLayout::MAX_PEERS]` | AIC computation order prepared by the host. Destinations in other groups come first, followed by peers in the same group and finally the local rank. |
| `ptrA` | `__gm__ ElementA*` | Address of the local left operand A of logical shape M × K. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Local address of weight matrix B of logical shape K × N. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrAScale` | `__gm__ ElementMxScaleA*` | Used only by the MX path. Each group of 32 values along K in a row of A shares a scale. |
| `layoutAScale` | `LayoutMxScaleA` | Shape and strides of A's group scales for computing block offsets. |
| `ptrBScale` | `__gm__ ElementMxScaleB*` | Used only by the MX path. Each group of 32 values along K in a column of B shares a scale. |
| `layoutBScale` | `LayoutMxScaleB` | Shape and strides of B's group scales for computing block offsets. |
| `ptrY` | `__gm__ ElementY*` | Actual write address of output Y in symmetric memory. The source rank and absolute row index locate the received shard. |
| `layoutY` | `LayoutY` | Row-major layout of output Y with shape (M × RankSize) × (N / RankSize). |
| `txBase` | `__gm__ uint8_t*` | Start of the symmetric region, where the send slot and destination identify each result block. A single round uses one slot. Multiple rounds alternate between two slots. |
| `readyWorkspace` | `GM_ADDR` | Symmetric workspace containing ready flags for each source rank. |
| `prodPeerDone` | `__gm__ volatile uint64_t*` | Progress table indexed by send slot, destination rank, and AIC core. Each value includes the invocation ID and absolute round number. Each AIV core waits for all AIC cores serving its destination. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Use MX multiplication, distribute results by column, and write the local block directly to Y.
using Kernel = Catccos::DGemm::Kernel::QuantMatmulAllToAll<
    BlockMmad, BlockMmadScheduler, BlockComm, CommScheduler, true>;

Kernel op;
op(params);
```

- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README_en.md) · [`ascend950_quant_matmul_alltoall_device.h`](../../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h#L79)

**Direct dependencies** · [Hierarchical Completion Notifications](../../comm/tile/tile_hierarchical_ready.md)

## Constraints

- `N` must be divisible by RankSize and `N / RankSize` must be a multiple of the matrix multiplication block width. `K` must be a multiple of 32 and `commInterval` must be positive.
- The example supports 2 to 32 ranks, with at most 16 per group. `laneNum` must be between 1 and 4 and match the SHMEM QP settings. Each shard per QP per round must fit in 256 MiB.
- Both the source and destination element types of the communication block must be `uint8_t`.
- [`GetWorkspaceSize`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L444) returns 0. The send slots, output Y, and completion flags share one symmetric memory allocation. See [`SymLayout::TotalBytes`](../../../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L462) for the required size.
