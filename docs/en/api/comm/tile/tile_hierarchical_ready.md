# TileHierarchicalReady

[简体中文](../../../../zh/api/comm/tile/tile_hierarchical_ready.md)

> [Source](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Sends completion notifications and waits for locally received data to become ready before computation in hierarchical communication.

**Operators** QuantMatmul AllToAll, hierarchical AllToAll · **Model** General

Workspace contains one receive slot per source, one send slot per destination, then a local summary slot. Each slot occupies 64 bytes. Allocate symmetrically and zero before the first launch. All ranks increment `epoch` from 1, use greater-than-or-equal comparisons, and preserve slot contents across rounds. See [Completion notifications](../../../design/synchronization.md) for wait scope.

**Inheritance** `TileHierarchicalReady` is a non-template class. `CopyTransport` aliases `Catccos::detail::CopyTransport`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`GetWorkspaceSize`](#getworkspacesize) | Computes notification space in bytes from the rank count, including initial alignment padding. |
| [`TileHierarchicalReady`](#tilehierarchicalready) | Aligns the workspace base to 64 bytes and records the local rank and rank count. |
| [`Notify`](#notify) | Publishes a round marker after the data to notify the peer that this rank's slice is ready. |
| [`WaitAll`](#waitall) | Waits locally for every source marker, then updates the local summary slot. |
| [`WaitReady`](#waitready) | Waits for the local summary slot to reach the specified round before other cores consume data. |
| [`WaitSource`](#waitsource) | Waits for one source marker only, skipping the others. |

## API Reference

### `GetWorkspaceSize`

**Source** [`tile_hierarchical_ready.hpp` L37](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L37) · `Catccos::Comm::Tile`

### Description

Returns `(2 × rankSize + 1) × 64 + 63` bytes, including 63 bytes for initial alignment.

### Declaration

```cpp
static size_t GetWorkspaceSize(uint32_t rankSize);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |

### Constraints

Returns bytes including alignment padding. All ranks must allocate and zero symmetric memory using the same `rankSize`.

### Example

```cpp
// Compute total bytes for local receive, send, and summary slots on the host.
auto bytes = Catccos::Comm::Tile::TileHierarchicalReady::GetWorkspaceSize(rankSize);
```

### `TileHierarchicalReady`

**Source** [`tile_hierarchical_ready.hpp` L43](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L43) · `Catccos::Comm::Tile`

### Description

Aligns the workspace base to 64 bytes and records the local rank and rank count.

### Declaration

```cpp
TileHierarchicalReady(GM_ADDR workspace, uint32_t rankIdx, uint32_t rankSize);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `workspace` | `GM_ADDR` | Base of the shared workspace storing completion markers. |
| `rankIdx` | `uint32_t` | Zero-based local rank ID in the current communication group. |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |

### Constraints

`rankIdx` must be below `rankSize`. Zero symmetric workspace before the first launch and preserve it between consecutive windows.

### Example

```cpp
// Each rank creates a readiness notifier from its own symmetric workspace.
Catccos::Comm::Tile::TileHierarchicalReady ready(workspace, rankIdx, rankSize);
```

### `Notify`

**Source** [`tile_hierarchical_ready.hpp` L60](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L60) · `Catccos::Comm::Tile`

### Description

Publishes a round marker after the data to notify the peer that this rank's slice is ready.

### Declaration

```cpp
void Notify(
    uint32_t peer, CopyTransport transport, uint32_t epoch, uint32_t qpNum, __ubuf__ uint32_t* scratch,
    uint32_t eventId, __gm__ uint32_t* immutableEpoch = nullptr);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `peer` | `uint32_t` | Destination rank to notify. Use the local rank for MTE. |
| `transport` | `CopyTransport` | Transport to this peer. Use `Mte`, `Udma`, or `Rdma`. |
| `epoch` | `uint32_t` | Progress ID to publish or wait for. Participating ranks must use the same value in a round. |
| `qpNum` | `uint32_t` | Queue pairs used for this round's data. With multiple queues, wait for all data queues before notifying over QP 0. |
| `scratch` | `__ubuf__ uint32_t*` | 256-byte UB workspace reserved for this AIV. Must be idle before the call. |
| `eventId` | `uint32_t` | Event ID for pipeline synchronization within the core. |
| `immutableEpoch` | `__gm__ uint32_t* = nullptr` | Optional symmetric address prefilled with `epoch`. For single-queue RDMA, keep the value unchanged until transfer completion. |

### Constraints

After submitting all data and scales for one destination this round, call once from the AIV that exclusively owns that rank's queues and send slot. MTE is local only. With a single ordered RDMA queue and `immutableEpoch`, the call returns immediately after submitting the notification. Wait for QP 0 before reusing data or the epoch value.

### Example

```cpp
// The AIV responsible for this peer publishes the round marker after the last Put.
ready.Notify(peer, transport, epoch, qpNum, scratch, eventId);
```

### `WaitAll`

**Source** [`tile_hierarchical_ready.hpp` L104](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L104) · `Catccos::Comm::Tile`

### Description

Waits locally for every source marker, then updates the local summary slot.

### Declaration

```cpp
void WaitAll(uint32_t epoch);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `epoch` | `uint32_t` | Progress ID to publish or wait for. Participating ranks must use the same value in a round. |

### Constraints

Only one coordinating core per rank calls this in increasing round order. Every source, including the local rank, must notify this rank.

### Example

```cpp
// The coordinator collects all source notifications and updates the local summary slot.
if (aivIdx == 0) {
    ready.WaitAll(epoch);
}
```

### `WaitReady`

**Source** [`tile_hierarchical_ready.hpp` L115](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L115) · `Catccos::Comm::Tile`

### Description

Waits for the local summary slot to reach the specified round before other cores consume data.

### Declaration

```cpp
void WaitReady(uint32_t epoch) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `epoch` | `uint32_t` | Progress ID to publish or wait for. Participating ranks must use the same value in a round. |

### Constraints

Requires a local core to call `WaitAll(epoch)`. Confirms local input readiness only. Other ranks may still be receiving data.

### Example

```cpp
// Wait for the local summary slot before compute cores read the entire window.
ready.WaitReady(epoch);
```

### `WaitSource`

**Source** [`tile_hierarchical_ready.hpp` L124](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L124) · `Catccos::Comm::Tile`

### Description

Waits for one source marker only, skipping the others.

### Declaration

```cpp
void WaitSource(uint32_t source, uint32_t epoch) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `source` | `uint32_t` | Source rank to wait for. |
| `epoch` | `uint32_t` | Progress ID to publish or wait for. Participating ranks must use the same value in a round. |

### Constraints

`source` must be within the communication domain. Skip the local source if it did not publish a notification. This operation leaves the summary slot unchanged.

### Example

```cpp
// Wait for just one source when computation depends only on that rank.
ready.WaitSource(source, epoch);
```

## Complete Example

```cpp
// Hierarchical AllToAll submitted the data. The core handling this peer publishes the notification.
ready.Notify(peer, transport, epoch, qpNum, scratch, eventId);
// One local core aggregates notifications. Other consumers wait for the summary slot.
if (aivIdx == 0) {
    ready.WaitAll(epoch);
} else {
    ready.WaitReady(epoch);
}
```

## Examples and Source Code

- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README_en.md) · [`ascend950_hierarchical_alltoall_host.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_host.h)
