# AllToAll MatMul (BF16 / MXFP8)

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_alltoall_matmul_fused.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

Windowed AllToAll MatMul on Ascend 950PR&950DT series products. Ranks exchange row shards of A. Each receiver multiplies each source's K shard by the corresponding part of local B and accumulates the products. Both BF16 and MXFP8 paths are available. In the example, `M` is the local output row count and `K` is the full reduction length. The host converts these to the total row count of input A, `m = M × RankSize`, and the local shard width, `localK = K / RankSize`, and passes them in `problemShape`.

## Class Template Overview

[`Ascend950AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L353) is a class template with no explicit base class. The type aliases [`Ascend950MxFp8AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L803) and [`Ascend950Bf16AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L806) set `IsQuantized` to `true` and `false`, respectively. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L492) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockComm_, class BlockCommScheduler_, bool IsQuantized>
class Ascend950AllToAllMatmul {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockComm_` | `class` | Sends row blocks of A to receive slots on other ranks. The MXFP8 path also sends scales. Matrix cores read the local shard directly. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `IsQuantized` | `bool` | Set to `true` for MXFP8 inputs with two sets of scales or `false` for BF16 inputs. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Ring-window capacity helpers

`AllToAllMatmul::GetRingBufferBytes`, `GetReadyBytes` and `GetSymmetricBytes` compute transmit, ready-marker and total symmetric-memory sizes from window rows, slot count, RankSize and element sizes. The host uses these values to allocate symmetric memory, while the kernel receives the allocated base address.

### Kernel Parameters

`Arguments` is a type alias. Setting `IsQuantized` to `false` selects the BF16 host arguments and setting it to `true` selects the MXFP8 host arguments. Both paths construct `Params` through [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L463).

#### Host · [`Bf16AllToAllMatmulArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L305)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `Catlass::GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Pass `[m, N, localK]`. The value of m must be divisible by RankSize, and N must be a multiple of 16. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks in the exchange. Must be at least 2. |
| `windowRows` | `uint32_t` | Number of rows processed per window. Must be a positive multiple of 256. |
| `ptrA` | `GM_ADDR` | Local row-major input A of shape `[m, localK]`, split into equal row blocks by destination rank. |
| `ptrB` | `GM_ADDR` | Full local column-major weight matrix B of shape `[localK × RankSize, N]`. |
| `ptrC` | `GM_ADDR` | Local row-major output C of shape `[m / RankSize, N]`, denoted by `[M, N]` in the example. |
| `ptrSymmetric` | `GM_ADDR` | Symmetric memory for send and receive windows, scales, and synchronization flags. The base address must be aligned to 512 bytes. |
| `baseTicket` | `uint32_t = 0` | Initial synchronization ticket. Zero-based window w uses `baseTicket + w + 1`. The final ticket must fit in `uint32_t`. |
| `requestedSlots` | `uint32_t = AllToAllMatmul::DEFAULT_RING_SLOTS` | Requested number of ring buffer slots. At least 2 are required. The default constant specifies 4 slots. |

#### Host · [`MxFp8AllToAllMatmulArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L318)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `windowRows`, `ptrA`, `ptrB`, `ptrC`, `ptrSymmetric`, `baseTicket`, and `requestedSlots`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `Catlass::GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. Pass `[m, N, localK]`. The value of m must be divisible by RankSize, and N must be a multiple of 16. For MXFP8, localK must be a multiple of 64. |
| `ptrScaleA` | `GM_ADDR` | MX scales for A, one per group of 32 values along localK in each row. |
| `ptrScaleB` | `GM_ADDR` | MX scales for B, one per group of 32 values along the full K dimension in each column. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L408)

Fields with matching names and types have the same meaning as in the table above. These include `rankIdx`, `rankSize`, `windowRows`, and `baseTicket`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `chunkM` | `uint32_t` | Row count per destination, equal to `m / RankSize` and denoted by M in the example. |
| `recvSlotRows` | `uint32_t` | Rows reserved per window in a receive slot, including alignment padding. |
| `fullK` | `uint32_t` | Full K dimension for matrix multiplication after the exchange, equal to localK × RankSize. |
| `localK` | `uint32_t` | Length of the K dimension contributed by each source rank. |
| `n` | `uint32_t` | Number of columns in output C, equal to N in the problem shape. |
| `slotCount` | `uint32_t` | Actual number of slots used in rotation to receive data. |
| `windowCount` | `uint32_t` | Number of windows per destination shard, equal to chunkM / windowRows rounded up. |
| `ptrSourceA` | `__gm__ ElementComm*` | Original A. AIC cores read the local row block and AIV cores locate the row blocks to send to each destination. |
| `ptrTxA` | `__gm__ ElementComm*` | Symmetric buffer for staging A before RDMA transfers between groups. UDMA transfers within a group read the original A directly. |
| `ptrTxScaleA` | `__gm__ ElementComm*` | Staging buffer for scales corresponding to A, used only by the MXFP8 path for RDMA transfers between groups. |
| `ptrRecvA` | `__gm__ ElementA*` | Receive buffer partitioned by slot and source rank. Each slot reserves `RankSize − 1` shards. The local row block is read directly from `ptrSourceA`. |
| `ptrB` | `__gm__ ElementB*` | Full local column-major weight matrix B of shape `[localK × RankSize, N]`. |
| `ptrC` | `__gm__ ElementC*` | Local row-major output C of shape `[m / RankSize, N]`, denoted by `[M, N]` in the example. |
| `ptrReady` | `GM_ADDR` | Address of the cross-rank ready flags for receive windows. |
| `ptrReadyValues` | `__gm__ uint32_t*` | Array of flag values for RDMA notifications between groups, indexed by remote group peer and slot. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `decltype(tla::MakeLayoutFromTag(Catlass::layout::RowMajor(0U, 0U, 0U)))` | Shape and strides of result matrix C for computing block offsets. |
| `scales` | `ScaleParams` | For MXFP8, stores source and received scales for A, scales for B, and their layouts. Empty for BF16. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Use the MXFP8 alias to exchange A and its scales, then compute by window.
using Kernel = Catccos::DGemm::Kernel::Ascend950MxFp8AllToAllMatmul<
    BlockMmad, BlockComm, CommScheduler>;

Kernel op;
op(params);
```

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README_en.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h#L56)

**Direct dependencies** · [Hierarchical Barrier](../../comm/kernel/ascend950_hierarchical_barrier.md) · [Hierarchical Completion Notifications](../../comm/tile/tile_hierarchical_ready.md)

## Constraints

- `m` must be divisible by RankSize and `N` must be a multiple of 16. The MXFP8 path requires `localK` to be a multiple of 64.
- The full reduction length is `localK × RankSize`. `BlockComm_` uses one-byte elements and transfer offsets are in bytes.
- The kernel supports 2 to 32 ranks in one group or two equally sized groups, with at most 16 ranks per group. UDMA-only configurations support one group.
- `windowRows` must be a positive multiple of 256 and `requestedSlots` must be at least 2. Align the symmetric memory base address to 512 bytes.
- When grouping scales across multiple blocks (`L1_SCALE_FACTOR_K > 1`), `localK` must be a multiple of `L1_TILE_K × L1_SCALE_FACTOR_K`.
