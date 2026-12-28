# TilePeerProgress

[简体中文](../../../../zh/api/comm/tile/tile_peer_progress.md)

> [Source](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic tile template that tracks communication progress per rank by block count or round.

**Operators** AllToAllV Grouped MatMul and Grouped MatMul AllToAllV · **Model** MoE

`RemoteAtomic` increments a total counter on the peer and requires remote atomic operations. `LocalPublish` records per-peer progress locally for peers to read. Each slot occupies 64 bytes. Remote atomic mode needs one slot. Local publish mode needs one slot per peer.

For block counts, confirm each Put completes before calling `AddBlock`. For rounds, confirm all Gets from the same source this round complete before calling `FinishRound`. Do not mix the two counting methods.

**Inheritance** `TilePeerProgress` is a class template. `Mode` uses the `PeerProgressMode` enum. `MaxRanks` sets the capacity of the slots and per-core counter arrays. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`TilePeerProgress`](#tilepeerprogress) | Binds shared progress slots and the local rank for publishing and waiting on progress. |
| [`Reset`](#reset) | Lets the synchronization core zero local progress slots before the initialization barrier. Accumulated expected counts in the object remain unchanged. |
| [`AddBlock`](#addblock) | Increments the corresponding progress counter after one block transfer completes. |
| [`FinishRound`](#finishround) | Reports round completion. Remote atomic mode increments once. Local publish mode writes the round. |
| [`ExpectBlocks`](#expectblocks) | Accumulates the expected block count for this source. Local publish mode waits here for peer progress. |
| [`ExpectRound`](#expectround) | Records expected progress this round. Local publish mode waits here for the peer's round. |
| [`WaitTotal`](#waittotal) | Remote atomic mode waits for the local total to reach the target. Local publish mode needs no further wait. |

## Template Parameters

```cpp
template <PeerProgressMode Mode, uint32_t MaxRanks>
class TilePeerProgress;
```

### [`TilePeerProgress`](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L26)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `Mode` | `PeerProgressMode` | `RemoteAtomic` increments a remote total. `LocalPublish` records per-peer progress locally. |
| `MaxRanks` | `uint32_t` | Maximum rank count in the communication domain. Determines address table or slot capacity. |

## API Reference

### `TilePeerProgress`

**Source** [`tile_peer_progress.hpp` L34](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L34) · `Catccos::Comm::Tile`

### Description

Binds shared progress slots and the local rank for publishing and waiting on progress.

### Declaration

```cpp
TilePeerProgress(GM_ADDR slots, uint32_t rank);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `slots` | `GM_ADDR` | Base of the shared workspace storing completion markers. |
| `rank` | `uint32_t` | Zero-based local rank ID in the current communication group. |

### Constraints

`MaxRanks` must cover all actual ranks. Each slot uses 64 bytes. Remote addition needs one slot, local publication one per peer.

### Example

```cpp
// Publish progress locally on each rank when the link lacks remote atomic support.
using namespace Catccos::Comm::Tile;
TilePeerProgress<PeerProgressMode::LocalPublish, 32> progress(slots, rank);
```

### `Reset`

**Source** [`tile_peer_progress.hpp` L38](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L38) · `Catccos::Comm::Tile`

### Description

Lets the synchronization core zero local progress slots before the initialization barrier. Accumulated expected counts in the object remain unchanged.

### Declaration

```cpp
void Reset(uint32_t rankSize) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |

### Constraints

Only the local synchronization core calls this before the initialization barrier. Reconstruct the object to restart expected counts for a new task.

### Example

```cpp
// Clear local slots after initialization and before the first communication batch.
progress.Reset(rankSize);
```

### `AddBlock`

**Source** [`tile_peer_progress.hpp` L48](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L48) · `Catccos::Comm::Tile`

### Description

Increments the corresponding progress counter after one block transfer completes.

### Declaration

```cpp
void AddBlock(uint32_t peer) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `peer` | `uint32_t` | Destination rank of this Put block. |

### Constraints

Call once per completed Put block. Confirm the write completed before updating the count.

### Example

```cpp
// AllToAllV Grouped MatMul reports another completed block write.
progress.AddBlock(peer);
```

### `FinishRound`

**Source** [`tile_peer_progress.hpp` L59](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L59) · `Catccos::Comm::Tile`

### Description

Reports round completion. Remote atomic mode increments once. Local publish mode writes the round.

### Declaration

```cpp
void FinishRound(uint32_t peer, int32_t epoch) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `peer` | `uint32_t` | Source rank for Gets this round. |
| `epoch` | `int32_t` | Progress ID to publish or wait for. Participating ranks must use the same value in a round. |

### Constraints

One AIV core handles all Gets from this source. Call only after all complete this round. Do not mix with block counting.

### Example

```cpp
// Grouped MatMul AllToAllV has read all blocks from this source this round.
progress.FinishRound(peer, commIdx + 1);
```

### `ExpectBlocks`

**Source** [`tile_peer_progress.hpp` L71](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L71) · `Catccos::Comm::Tile`

### Description

Accumulates the expected block count for this source. Local publish mode waits here for peer progress.

### Declaration

```cpp
void ExpectBlocks(uint32_t peer, uint32_t blocks);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `peer` | `uint32_t` | Rank from which the local rank expects data. |
| `blocks` | `uint32_t` | Additional blocks expected from this source. |

### Constraints

Pass only newly expected blocks this round in `blocks`. Local publish mode waits per source. Remote atomic mode also requires `WaitTotal` after traversal.

### Example

```cpp
// Register this round's expected receive blocks from the scheduler.
progress.ExpectBlocks(peer, scheduler.GetReceiveBlocks(commIdx, peer));
```

### `ExpectRound`

**Source** [`tile_peer_progress.hpp` L82](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L82) · `Catccos::Comm::Tile`

### Description

Records expected progress this round. Local publish mode waits here for the peer's round.

### Declaration

```cpp
void ExpectRound(uint32_t peer, int32_t epoch);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `peer` | `uint32_t` | Peer expected to fetch data from the local rank. |
| `epoch` | `int32_t` | Progress ID to publish or wait for. Participating ranks must use the same value in a round. |

### Constraints

Pair with `FinishRound`. Rounds increase from 1. Register each participating peer once per round.

### Example

```cpp
// Check whether the peer has fetched this round's local data.
progress.ExpectRound(peer, commIdx + 1);
```

### `WaitTotal`

**Source** [`tile_peer_progress.hpp` L92](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L92) · `Catccos::Comm::Tile`

### Description

Remote atomic mode waits for the local total to reach the target. Local publish mode needs no further wait.

### Declaration

```cpp
void WaitTotal() const;
```

### Parameters

No explicit parameters.

### Constraints

Call after visiting all peers. For remote addition, prevent the next round from contributing counts early.

### Example

```cpp
// After registering expected counts for all sources, wait for the local total to reach the target.
progress.WaitTotal();
```

Referenced by · [AllToAllV Grouped MatMul](../../dgemm/kernel/ascend950_alltoallv_grouped_matmul.md) · [Grouped MatMul AllToAllV (TLA)](../../dgemm/kernel/grouped_matmul_alltoallv_tla.md)
