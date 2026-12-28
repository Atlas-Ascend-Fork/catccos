# Communication backends and cross-rank synchronization

[简体中文](../../../zh/api/arch/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../include/catccos/arch) · [CATCCOS API List](../README.md) · [Operator examples](../../operators.md)

Access communication buffers and synchronize ranks through SHMEM, HCCL or HCOMM.

## API List

| Component | Description |
| --- | --- |
| [Ascend950HcommComm](ascend950_hcomm_comm.md) | Initialize HCOMM and run FP16 AllGather. This wrapper's `CrossRankSync` does nothing. |
| [CrossRankSync](cross_rank_sync.md) | Write, check and reset local or remote flags. |
| [HcclComm](hccl_comm.md) | Access communication windows through MC², query rank IDs and synchronize ranks. |
| [ShmemComm](shmem_comm.md) | Locate each rank's symmetric memory, query rank IDs and synchronize ranks. |

## API Breakdown

### Access data through a communication backend

The three backends in `Catccos::Arch` use different buffers. Select a backend based on its `Init` arguments. Check where the data resides and when it is safe to read.

| Key member | Purpose |
| --- | --- |
| [`ShmemComm::Init`](shmem_comm.md#api-reference) · [`GetPeerMem`](shmem_comm.md#api-reference) | Pass the local symmetric memory base. For a given rank, `shmem_ptr` returns the corresponding peer address. [`CrossRankSync()`](shmem_comm.md#api-reference) calls the SHMEM global barrier. |
| [`HcclComm::Init`](hccl_comm.md#api-reference) · [`GetPeerMem`](hccl_comm.md#api-reference) | Pass the MC² configuration to record each rank's communication window. Specify a rank to retrieve its window. [`CrossRankSync()`](hccl_comm.md#api-reference) exchanges counters at the end of each window and waits for all ranks. |
| [`Ascend950HcommComm::AllGather`](ascend950_hcomm_comm.md#api-reference) | The AIV submits FP16 AllGather and waits for completion. Read the local receive buffer on success. [`GetPeerMem`](ascend950_hcomm_comm.md#api-reference) always returns local workspace. [`CrossRankSync()`](ascend950_hcomm_comm.md#api-reference) does nothing. |

### Exchange flags directly between ranks

[`Catccos::Arch::CrossRankSync`](cross_rank_sync.md#api-index) is a standalone function. The AIV assigned to the local rank publishes a flag. Each remaining AIV checks its assigned source's local receive slot.

| Key member | Purpose |
| --- | --- |
| [`SetRankFlag`](cross_rank_sync.md#api-index) · [`SetRemoteRankFlag`](cross_rank_sync.md#api-index) | Write the flag to the local slot, then send the entire slot asynchronously. The transmitted value comes from that slot. |
| [`FinalizeRemoteRankFlag`](cross_rank_sync.md#api-index) | Wait for RoCE writes to a given peer. If several peers share one source slot, wait for each before overwriting it. |
| [`CheckRankFlag`](cross_rank_sync.md#api-index) · [`CheckRankOverFlag`](cross_rank_sync.md#api-index) | The first check requires an exact match. The second also accepts a larger value. Use [`CheckRemoteRankFlag`](cross_rank_sync.md#api-index) to read a peer's flag. |
