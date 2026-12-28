# Communication Blocks

[简体中文](../../../../zh/api/comm/block/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/comm/block) · [CATCCOS API List](../../README.md) · [Template Selection Guide](../../../design/template_selection.md) · [Operator Examples](../../../operators.md)

Communication blocks select the ranks, data blocks, and transports for each core and schedule transfers within a block.

## API List

### Scheduling and Partitioning

| Component | Description |
| --- | --- |
| [HierarchicalCommSwizzle](comm_block_hierarchical_swizzle.md) | Assigns peers, links, and data blocks to communication cores. |
| [BlockCommSwizzle](comm_block_swizzle.md) | Maps a core ID and round to a peer rank and block coordinates. |
| [BlockCommSchedulerAllToAllVAllGather](comm_block_scheduler_alltoallv_allgather.md) | Schedules block-level communication for AllToAllV Grouped MatMul on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products. |
| [BlockCommSchedulerAllToAllVGmm](comm_block_scheduler_alltoallv_gmm.md) | Assigns input transfers based on the token count of each expert. |
| [BlockCommSchedulerDispatch](comm_block_scheduler_dispatch.md) | Schedules block-level routing for Dispatch on Ascend 950PR&950DT series products. |
| [BlockCommSchedulerGmmAllToAllV](comm_block_scheduler_gmm_alltoallv.md) | Assigns return transfers based on the actual output length of each expert. |
| [BlockCommSchedulerReduceScatter](comm_block_scheduler_reduce_scatter.md) | Assigns reduce-scatter tasks and computes output offsets. |
| [BlockCommSchedulerReduceScatterAllToAllV](comm_block_scheduler_reducescatter_alltoallv.md) | Schedules block-level communication for Grouped MatMul AllToAllV on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products. |

### Block Transfers

| Component | Description |
| --- | --- |
| [Communication Dispatch Policies](../comm_dispatch_policy.md) | Configures transfers, quantization policies, and UB buffer stages. For hierarchical communication, the scheduler selects a transport per peer. |
| [CommBlock](comm_block.md) | Selects the copy implementation for a communication policy. |
| [CommBlock (Hierarchical Copy)](comm_block_hierarchical_copy.md) | Selects tiled MTE copies or multi-queue UDMA or RDMA transfers based on the link. |
| [CommBlock (Local Copy)](comm_block_local_copy.md) | Copies local data in blocks through UB. |
| [CommBlock (RDMA Copy)](comm_block_rdma_copy.md) | Uses RDMA to read or write remote blocks. |
| [CommBlock (Remote Chunk Copy)](comm_block_remote_chunk_copy.md) | Splits data at the block level for Dispatch GMM Dequant SwiGLU on Atlas A2 and Atlas A3. |
| [CommBlock (Remote Copy)](comm_block_remote_copy.md) | Schedules tile transfers between local and peer ranks. |
| [CommBlock (To Local Memory)](comm_block_to_local_mem.md) | Reads a block from shared memory into the local output region. |
| [CommBlock (To Shared Memory)](comm_block_to_share_mem.md) | Writes a local block to a specified position in shared memory. |

### Quantization and Routing

| Component | Description |
| --- | --- |
| [BlockEpilogue (Column-Wise Dequant)](block_per_tensor_dequant.md) | Reads scales along N and applies the same scale to every element in a column. |
| [BlockQuantizeBf16Fp8 / BlockQuantizeBf16Int8](block_quantize.md) | Quantizes rows at the block level for Dispatch on Ascend 950PR&950DT series products. |
| [CommBlockDispatch](comm_block_dispatch.md) | Distributes tokens at the block level for Dispatch on Ascend 950PR&950DT series products. |
| [CommBlockMxQuant](comm_block_mx_quant.md) | Quantizes data in MX groups and generates scales. |

## API Breakdown

### Mapping Core IDs to Communication Blocks

Schedulers in `Catccos::Comm::Block` select the block for the current core. `CommBlock` transfers it. Each scheduler interprets task IDs differently.

| Key Member | Behavior |
| --- | --- |
| [`BlockCommSwizzle::UpdateProblem()`](comm_block_swizzle.md#api-index) | Pass `[valid rows, columns, ranks]` each AllGather round to update the grid. The last round repartitions the remaining rows. |
| [`BlockCommSwizzle::GetBlockCoord()`](comm_block_swizzle.md#api-index) | Takes a task ID shared across communication cores and returns `[row block, column block, destination rank]`. Each core advances by [`GetRealCore()`](comm_block_swizzle.md#api-index). |
| [`HierarchicalCommSwizzle::IsActiveCore()`](comm_block_hierarchical_swizzle.md#api-reference) | Hierarchical AllToAll assigns peers by AIV core ID. Skip idle cores, then call [`GetPeer()`](comm_block_hierarchical_swizzle.md#api-reference) to get the peer rank. |
| [`HierarchicalCommSwizzle::GetCoreLoop()`](comm_block_hierarchical_swizzle.md#api-reference) | Returns the block count for this core in the current window. For nonempty windows, MTE partitions rows. UDMA and RDMA each use one block for all data for that peer. |
| [`CommBlock::operator()`](comm_block_hierarchical_copy.md#api-reference) | The hierarchical specialization takes source and destination views, valid dimensions, peer, and transport. A return value of `true` means a network request was submitted. Confirm completion before reusing the buffer. |

### Mapping Token Counts to Send and Receive Offsets

Variable-length exchanges compute offsets from actual token counts per rank. The first two schedulers below belong to `Catlass::Gemm::Block`. `CommBlockDispatch` belongs to `Catccos::Comm::Block`.

| Key Member | Behavior |
| --- | --- |
| [`BlockCommSchedulerAllToAllVGmm::GetRemapperDst()`](comm_block_scheduler_alltoallv_gmm.md#api-reference) | For exchange before compute, maps a source rank and local expert block to its starting row in the MatMul input. |
| [`BlockCommSchedulerGmmAllToAllV::GetRemapperSrc()`](comm_block_scheduler_gmm_alltoallv.md#api-reference) | For compute before exchange, locates the MatMul output slice to return using cumulative expert row counts. |
| [`CommBlockDispatch::InitRouting()`](comm_block_dispatch.md#api-reference) | Uses send row counts per destination and receive prefix sums to generate send and receive offsets and destination order for [staged sends](comm_block_dispatch.md#api-reference) or [direct sends](comm_block_dispatch.md#api-reference). |

## Template Selection Guide

Identify the rank holding the data, then pass the corresponding [communication policy](../comm_dispatch_policy.md) as the first template argument of `CommBlock`.

- **Local data only**. Use [`AtlasCommLocalCopy`](../comm_dispatch_policy.md#api-index) for [local copies](comm_block_local_copy.md).
- **One transport for all peers**. Use the [remote copy specializations](comm_block_remote_copy.md) of `AtlasCommRemoteCopy` for MTE and `AtlasCommUdmaRemoteCopy` for UDMA. Use [`AtlasA2CommRdmaCopy`](comm_block_rdma_copy.md) for RDMA on Atlas A2.
- **Different transports per peer**. Pass the transport returned by [HierarchicalCommSwizzle](comm_block_hierarchical_swizzle.md#api-reference) to the [copy block for `AtlasCommHierarchicalCopy`](comm_block_hierarchical_copy.md#api-reference).
