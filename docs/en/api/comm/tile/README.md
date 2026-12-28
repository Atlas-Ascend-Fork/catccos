# Communication Tiles

[简体中文](../../../../zh/api/comm/tile/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/comm/tile) · [CATCCOS API List](../../README.md) · [Template Selection Guide](../../../design/template_selection.md) · [Operator Examples](../../../operators.md)

Communication tiles read and write individual blocks, publish readiness flags, and wait for peer progress.

## API List

### Reads, Writes, and Type Conversion

| Component | Description |
| --- | --- |
| [CopyInt4GmToUbRowMajor / CopyInt4UbToGmRowMajor](copy_int4_rowmajor.md) | Transfers packed INT4 data between GM and UB by row. |
| [CopyUb2Gm](copy_ub_to_gm.md) | Writes data from UB back to GM using the destination layout. |
| [TileRemoteChunkCopy](tile_remote_chunk_copy.md) | Copies tiles to two outputs for Dispatch GMM Dequant SwiGLU on Atlas A2 and Atlas A3. |
| [TileRemoteCopy](tile_remote_copy.md) | Reads and writes across ranks over the selected link. |
| [TileRemoteCopyLocalUbToShmem](tile_remote_copy_local_ub_to_shmem.md) | Writes local UB data to peer symmetric memory. |
| [TileRemoteCopyShmemToLocalUb](tile_remote_copy_shmem_to_local_ub.md) | Reads peer symmetric memory into local UB. |

### Progress and Synchronization

| Component | Description |
| --- | --- |
| [TileHierarchicalReady](tile_hierarchical_ready.md) | Sends completion notifications and waits for locally received data to become ready. |
| [TilePeerProgress](tile_peer_progress.md) | Tracks each rank's communication progress by block count or round. |

## API Breakdown

### Transferring a Tile

Communication tiles are in `Catccos::Comm::Tile`. Locate the source and destination origins before calling, then copy the valid extent. The last block can be smaller than the configured tile.

| Key Member | Behavior |
| --- | --- |
| [`TileRemoteCopy::Params::TileShape()`](tile_remote_copy.md#api-index) | Returns `[tile rows, tile columns]`. Dynamic mode reads runtime parameters. [Static mode](tile_remote_copy.md#api-index) uses the template type. |
| [`TileRemoteCopy::operator()`](tile_remote_copy.md#api-index) | Pass destination and source tensors and layouts, valid rows and columns, UB workspace, event ID, and peer rank. MTE copies valid rows and columns. Current RDMA and UDMA specializations transfer contiguous data using the source row stride, including row padding. |
| [`TileRemoteChunkCopy::CopyGmToUbC`](tile_remote_chunk_copy.md#description) | A dual-output copy first reads packed rows into UB, then writes the data matrix through `CopyUbToGmD0` and the scale vector through `CopyUbToGmD1`. |

### Checking When Data Is Ready

| Key Member | Behavior |
| --- | --- |
| [`TileHierarchicalReady::Notify()`](tile_hierarchical_ready.md#api-reference) | After submitting this round's data and scales for a peer, publish the round marker to the peer's slot reserved for the local rank. |
| [`TileHierarchicalReady::WaitAll()`](tile_hierarchical_ready.md#api-reference) | One local core waits for every source marker to reach the specified round, then updates the local summary slot. This confirms only local receipt of all data. |
| [`TilePeerProgress::AddBlock()`](tile_peer_progress.md#api-reference) | Increment once after writing each Put block. The receiver uses [`ExpectBlocks()`](tile_peer_progress.md#api-reference) to register new blocks expected per source this round. |
| [`TilePeerProgress::FinishRound()`](tile_peer_progress.md#api-reference) | Report once per source after a full round of Gets. The data provider registers the round with [`ExpectRound()`](tile_peer_progress.md#api-reference). |
| [`TilePeerProgress::WaitTotal()`](tile_peer_progress.md#api-reference) | After visiting all peers, remote atomic mode waits for the local total to reach its target. Local publish mode already waited for each peer and returns immediately. |

## Template Selection Guide

- **Transfer direction**. Use [`Put`](tile_remote_copy.md#api-index) to send to a peer or [`Get`](tile_remote_copy.md#api-index) to fetch from a peer. Both examples use MTE. See [TileRemoteCopy](tile_remote_copy.md) for other transports.
- **Sources required for computation**. Use [`WaitSource`](tile_hierarchical_ready.md#api-reference) for a single source. For all sources, have one core call [`WaitAll`](tile_hierarchical_ready.md#api-reference). Other local cores can wait for the summary with [`WaitReady`](tile_hierarchical_ready.md#api-reference).
- **Progress by block or round**. Use `RemoteAtomic` when the link supports remote atomic addition. For local-only counter updates, use `LocalPublish` and reserve one slot per peer. See [TilePeerProgress](tile_peer_progress.md).
