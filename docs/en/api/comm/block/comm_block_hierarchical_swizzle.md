# HierarchicalCommSwizzle

[简体中文](../../../../zh/api/comm/block/comm_block_hierarchical_swizzle.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that assigns peers, transports, and data blocks to communication cores.

**Operators** QuantMatmul AllToAll, hierarchical AllToAll · **Model** General

Each active AIV handles one rank. Local copies use MTE, other ranks in the configured group use UDMA, and other groups use RDMA. Filter idle cores with `IsActiveCore()`, get the peer and transport, then enumerate the core's blocks. See [Communication groups](../../../design/transport.md).

[View the block traversal diagram](../../../design/swizzle.md)

**Inheritance** `HierarchicalCommSwizzle` is a class template. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`HierarchicalCommSwizzle`](#hierarchicalcommswizzle) | Selects the destination rank, transport, and block count from the local rank and AIV core ID. |
| [`IsValidProblem`](#isvalidproblem) | Checks that the rank count is between 1 and `CoreCount_` and the local rank is valid. |
| [`IsActiveCore`](#isactivecore) | Checks whether this core has a valid peer. |
| [`GetTransport`](#gettransport) | Returns the transport used by this core, MTE, UDMA, or RDMA. |
| [`GetPeer`](#getpeer) | Returns this core's peer rank, equal to the supplied AIV core ID. |
| [`GetQpIndex`](#getqpindex) | Returns initial queue ID 0. The copy layer partitions data across QPs. |
| [`GetCommBlockM`](#getcommblockm) | Returns the maximum rows per local MTE block. |
| [`GetGroupSize`](#getgroupsize) | Returns the group size used to distinguish intra-group and inter-group transfers. |
| [`GetAicoreIdx`](#getaicoreidx) | Returns the AIV core ID passed to the constructor. |
| [`GetRealCore`](#getrealcore) | Returns the template's core limit, including idle cores. |
| [`GetCoreLoop`](#getcoreloop) | Returns this core's block count for the current communication window. Network transfers use 1 for active work and 0 when idle. |
| [`GetBlockCoord`](#getblockcoord) | Returns the block coordinates, including the rank dimension, for a block index. |
| [`IsValidBlock`](#isvalidblock) | Checks that the block belongs to this peer, its column index is 0, and its row block is in range. |
| [`GetBlockOffsetInRank`](#getblockoffsetinrank) | Returns the element offset within the window with column offset 0. Invalid blocks yield `[UINT32_MAX, UINT32_MAX]`. |
| [`GetActualBlockShape`](#getactualblockshape) | Returns the valid block shape within the window. Invalid blocks yield `[0, 0]`. |

## Template Parameters

```cpp
template <uint32_t CoreCount_ = 32, uint32_t GroupSize_ = 16, uint32_t CommBlockM_ = 64>
class HierarchicalCommSwizzle;
```

### [`HierarchicalCommSwizzle`](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L26)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `CoreCount_` | `uint32_t = 32` | Maximum logical core count. Must cover all ranks in the communication domain. |
| `GroupSize_` | `uint32_t = 16` | Consecutive ranks per group. Must match actual UDMA connectivity. |
| `CommBlockM_` | `uint32_t = 64` | Maximum rows per local MTE block. Does not affect network block counts. |

## API Reference

### `HierarchicalCommSwizzle`

**Source** [`comm_block_hierarchical_swizzle.hpp` L46](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L46) · `Catccos::Comm::Block`

### Description

Selects the destination rank, transport, and block count from the local rank and AIV core ID.

### Declaration

```cpp
HierarchicalCommSwizzle(DistMatrixCoord problemShape, uint32_t rank, uint32_t aicoreIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `DistMatrixCoord` | `[rows per rank, columns per rank, RankSize]`, three `uint32_t` values. The first two specify the current communication window. |
| `rank` | `uint32_t` | Zero-based local rank ID in the current communication group. |
| `aicoreIdx` | `uint32_t` | Physical AIV core ID, also the peer rank assigned to this core. |

### Constraints

`CoreCount_` and `CommBlockM_` must be positive. `GroupSize_` must be between 1 and `CoreCount_`. Groups must match the available links.

### Example

```cpp
// With 16 ranks per group and local rank 0, core 17 handles peer 17.
using Scheduler = Catccos::Comm::Block::HierarchicalCommSwizzle<32, 16, 64>;
Scheduler scheduler({257, 512, 32}, 0, 17);
```

### `IsValidProblem`

**Source** [`comm_block_hierarchical_swizzle.hpp` L67](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L67) · `Catccos::Comm::Block`

### Description

Checks that the rank count is between 1 and `CoreCount_` and the local rank is valid.

### Declaration

```cpp
bool IsValidProblem() const;
```

### Parameters

No explicit parameters.

### Constraints

Checks only rank count and local rank. Check for an empty matrix and core participation separately.

### Example

```cpp
// Check that the template covers this round's communication domain.
bool valid = scheduler.IsValidProblem();
```

### `IsActiveCore`

**Source** [`comm_block_hierarchical_swizzle.hpp` L73](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L73) · `Catccos::Comm::Block`

### Description

Checks whether this core has a valid peer.

### Declaration

```cpp
bool IsActiveCore() const;
```

### Parameters

No explicit parameters.

### Constraints

Only cores with IDs below the rank count participate. Even active cores run zero iterations for empty matrices.

### Example

```cpp
// Assign peers only to participating AIV cores.
if (scheduler.IsActiveCore()) {
    auto peer = scheduler.GetPeer();
}
```

### `GetTransport`

**Source** [`comm_block_hierarchical_swizzle.hpp` L77](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L77) · `Catccos::Comm::Block`

### Description

Returns the transport used by this core, MTE, UDMA, or RDMA.

### Declaration

```cpp
CopyTransport GetTransport() const;
```

### Parameters

No explicit parameters.

### Constraints

Query only when `IsActiveCore()` is true. Transport selection uses the configured group size. Verify hardware support first.

### Example

```cpp
// AllToAll uses MTE locally, UDMA within the group, and RDMA across groups.
auto transport = scheduler.GetTransport();
```

### `GetPeer`

**Source** [`comm_block_hierarchical_swizzle.hpp` L80](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L80) · `Catccos::Comm::Block`

### Description

Returns this core's peer rank, equal to the supplied AIV core ID.

### Declaration

```cpp
uint32_t GetPeer() const;
```

### Parameters

No explicit parameters.

### Constraints

Valid only for active cores. Idle core IDs may exceed the rank range.

### Example

```cpp
// Select this core's send slice by peer rank.
auto peer = scheduler.GetPeer();
```

### `GetQpIndex`

**Source** [`comm_block_hierarchical_swizzle.hpp` L84](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L84) · `Catccos::Comm::Block`

### Description

Returns initial queue ID 0. The copy layer partitions data across QPs.

### Declaration

```cpp
uint32_t GetQpIndex() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns only the initial QP ID. The copy block splits data across multiple QPs.

### Example

```cpp
// Get the peer's first queue ID, 0.
auto firstQp = scheduler.GetQpIndex();
```

### `GetCommBlockM`

**Source** [`comm_block_hierarchical_swizzle.hpp` L87](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L87) · `Catccos::Comm::Block`

### Description

Returns the maximum rows per local MTE block.

### Declaration

```cpp
uint32_t GetCommBlockM() const;
```

### Parameters

No explicit parameters.

### Constraints

This row count applies only to MTE. UDMA and RDMA cover the full communication window.

### Example

```cpp
// Get the maximum rows per local copy.
auto maxRows = scheduler.GetCommBlockM();
```

### `GetGroupSize`

**Source** [`comm_block_hierarchical_swizzle.hpp` L90](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L90) · `Catccos::Comm::Block`

### Description

Returns the group size used to distinguish intra-group and inter-group transfers.

### Declaration

```cpp
uint32_t GetGroupSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns the compile-time group size. Ranks in each group must be consecutive and support UDMA within the group.

### Example

```cpp
// Find the peer's group from its rank ID.
auto peerGroup = scheduler.GetPeer() / scheduler.GetGroupSize();
```

### `GetAicoreIdx`

**Source** [`comm_block_hierarchical_swizzle.hpp` L93](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L93) · `Catccos::Comm::Block`

### Description

Returns the AIV core ID passed to the constructor.

### Declaration

```cpp
uint32_t GetAicoreIdx() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns the physical AIV core ID passed to the constructor, even for idle cores.

### Example

```cpp
// Record the core ID responsible for this round.
auto core = scheduler.GetAicoreIdx();
```

### `GetRealCore`

**Source** [`comm_block_hierarchical_swizzle.hpp` L96](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L96) · `Catccos::Comm::Block`

### Description

Returns the template's core limit, including idle cores.

### Declaration

```cpp
uint32_t GetRealCore() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns the configured core limit. Use `IsActiveCore()` to check actual participation.

### Example

```cpp
// Check the maximum rank count the scheduler supports.
auto capacity = scheduler.GetRealCore();
```

### `GetCoreLoop`

**Source** [`comm_block_hierarchical_swizzle.hpp` L101](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L101) · `Catccos::Comm::Block`

### Description

Returns this core's block count for the current communication window. Network transfers use 1 for active work and 0 when idle.

### Declaration

```cpp
uint32_t GetCoreLoop() const;
```

### Parameters

No explicit parameters.

### Constraints

Counts blocks per window. Empty windows and idle cores yield 0. Nonempty network transfers yield 1. MTE rounds the row count divided by block height up.

### Example

```cpp
// Process this core's data one block at a time.
for (uint32_t i = 0; i < scheduler.GetCoreLoop(); ++i) {
    auto block = scheduler.GetBlockCoord(i);
}
```

### `GetBlockCoord`

**Source** [`comm_block_hierarchical_swizzle.hpp` L104](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L104) · `Catccos::Comm::Block`

### Description

Returns the block coordinates, including the rank dimension, for a block index.

### Declaration

```cpp
DistMatrixCoord GetBlockCoord(uint32_t commIdx) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Block index for this core in the current window, less than `GetCoreLoop()`. |

Returns `[commIdx, 0, peer]` as three `uint32_t` values. Each block spans all columns, so its column block index is 0.

### Constraints

`commIdx` starts at 0 and must be below `GetCoreLoop()`. This function generates coordinates without bounds checks.

### Example

```cpp
// Get [row block, 0, peer rank].
auto block = scheduler.GetBlockCoord(commIdx);
```

### `IsValidBlock`

**Source** [`comm_block_hierarchical_swizzle.hpp` L107](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L107) · `Catccos::Comm::Block`

### Description

Checks that the block belongs to this peer, its column index is 0, and its row block is in range.

### Declaration

```cpp
bool IsValidBlock(DistMatrixCoord block) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `block` | `DistMatrixCoord` | `[row, column, rank]`, three `uint32_t` values. Current task coordinates in blocks. |

### Constraints

The rank must match this core's peer, the column block must be 0, and the row block must be within this round's range.

### Example

```cpp
// Check rank and row block before using the coordinates.
bool valid = scheduler.IsValidBlock(block);
```

### `GetBlockOffsetInRank`

**Source** [`comm_block_hierarchical_swizzle.hpp` L114](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L114) · `Catccos::Comm::Block`

### Description

Returns the element offset within the window with column offset 0. Invalid blocks yield `[UINT32_MAX, UINT32_MAX]`.

### Declaration

```cpp
MatrixCoord GetBlockOffsetInRank(MatrixCoord block) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `block` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Current task coordinates in blocks. |

Returns `[row offset, 0]` as two `uint32_t` values. Valid MTE blocks start at row `block.row() × COMM_BLOCK_M`. Network blocks start at row 0.

### Constraints

Pass 2D block indices within a rank. The offset is relative to the window. Add the window origin when accessing the full tensor.

### Example

```cpp
// Drop the rank dimension and compute the element offset within the local matrix.
auto offset = scheduler.GetBlockOffsetInRank({block.row(), block.column()});
```

### `GetActualBlockShape`

**Source** [`comm_block_hierarchical_swizzle.hpp` L123](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L123) · `Catccos::Comm::Block`

### Description

Returns the valid block shape within the window. Invalid blocks yield `[0, 0]`.

### Declaration

```cpp
MatrixCoord GetActualBlockShape(MatrixCoord block) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `block` | `MatrixCoord` | `[row, column]`, two `uint32_t` values. Current task coordinates in blocks. |

Returns `[valid rows, valid columns]` as two `uint32_t` values. The last MTE block uses the remaining rows. UDMA and RDMA use the full window shape.

### Constraints

Pass block indices. Clip the last MTE block to the remaining rows. Network transfers span all rows and columns in the window.

### Example

```cpp
// For 257 rows and block height 64, the fifth local block copies just one row.
auto shape = scheduler.GetActualBlockShape({block.row(), block.column()});
```

## Complete Example

Rank 0 participates in a 32-rank AllToAll with 16 ranks per group. The current window has 257 rows and 512 columns per peer, with `CommBlockM_ = 64`.

| AIV Core | Peer | Transport | Blocks | Row Range in Window |
| --- | --- | --- | --- | --- |
| 0 | Rank 0 | MTE | 5 | `[0, 64)`, `[64, 128)`, `[128, 192)`, `[192, 256)`, `[256, 257)` |
| 1 | Rank 1 | UDMA | 1 | `[0, 257)` |
| 17 | Rank 17 | RDMA | 1 | `[0, 257)` |

The scheduler provides these block counts. The [hierarchical copy block](comm_block_hierarchical_copy.md) may split network blocks across multiple QPs.

```cpp
// In a 32-rank AllToAll with 16 ranks per group, AIV core 17 sends from rank 0 to rank 17.
using Scheduler = Catccos::Comm::Block::HierarchicalCommSwizzle<32, 16, 64>;
Scheduler scheduler({257, 512, 32}, 0, 17);
auto peer = scheduler.GetPeer();             // 17
auto transport = scheduler.GetTransport();   // Rdma
auto loops = scheduler.GetCoreLoop();        // 1, covering all 257 rows
```

## Examples and Source Code

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README_en.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h)
- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README_en.md) · [`ascend950_hierarchical_alltoall_device.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_device.h)
- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README_en.md) · [`ascend950_quant_matmul_alltoall_device.h`](../../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h)
