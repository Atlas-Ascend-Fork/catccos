# Transports and Rank Groups

[简体中文](../../zh/design/transport.md)

[Fusing Communication and Computation](README.md) · [Hierarchical AllToAll Example](../../../examples/ascend950_hierarchical_alltoall/README_en.md)

## 1 Choosing a Transfer Direction

Suppose an AIV core on rank 0 initiates the operation. `PUT` writes local data to rank 1 and `GET` reads data from rank 1 into local memory. Identify which argument represents the remote communication region before the call to avoid applying the remote offset twice.

| Operation | Data Source | Destination |
| --- | --- | --- |
| PUT | Source tensor on rank 0 | Destination buffer on rank 1 |
| GET | Source tensor on rank 1 | Destination buffer on rank 0 |

[CopyDirect](../api/detail/remote_copy_type.md) specifies the direction. Names such as AllGather and AllToAll describe the final data layout. Check the [tile specialization](../api/comm/tile/tile_remote_copy.md) to determine whether an implementation uses PUT or GET.

## 2 Choosing a Transport

[HierarchicalCommSwizzle](../api/comm/block/comm_block_hierarchical_swizzle.md) groups devices by rank index. The following example assumes two hosts with 16 devices each, ranks 0–15 in one UDMA domain, ranks 16–31 in another, and `GroupSize = 16`.

| Peer Accessed by Rank 0 | Selection Criterion | Transport | Transfer in the Current Round |
| --- | --- | --- | --- |
| Rank 0 | The peer is the local rank | MTE | Partition by row and transfer each tile through UB. |
| Ranks 1–15 | Another rank in the same group | UDMA | Submit the peer's shard for the current window. |
| Ranks 16–31 | A rank in a different group | RDMA | Submit the peer's shard over the network between groups. |

The group index is the integer quotient of `rank / GroupSize`. **Verify the links before assigning rank indices.** Consecutive indices alone do not establish UDMA connectivity. If one host contains multiple communication domains, verify that the example supports the required grouping and backend.

The table describes the hierarchical scheduler. A standard AllGather can also use MTE across ranks. QuantMatmul + AllToAll writes the local shard directly to Y during computation, avoiding an extra local transfer.

## 3 Choosing Shards and Queues

Each peer occupies a logical matrix of shape `[rows, columns]` in the current window. Assume `rows = 257` and `CommBlockM = 64`, with every block spanning all logical columns.

| Path | Blocks from the Scheduler | Transfer Behavior |
| --- | --- | --- |
| MTE | Five blocks of 64, 64, 64, 64, and 1 rows | [TileSwizzle](../api/comm/block/comm_block_hierarchical_copy.md) subdivides each block into tiles that fit on the core. |
| UDMA / RDMA | One logical block of 257 rows | Contiguous matrices can be submitted as a single transfer. For noncontiguous rows, transfer one row at a time to skip padding. |

QP stands for queue pair. With multiple QPs, one AIV core can distribute a peer's data across several queues. The number of cores assigned to that peer stays the same. The hierarchical transfer implementation reserves up to four queues and splits network requests into segments of up to 256 MiB. Check the limits of the example and the SHMEM initialization settings as well.

Continue with [block scheduling](swizzle.md) and [when to wait for queues](synchronization.md).
