# Synchronization

[简体中文](../../zh/design/synchronization.md)

[Fusing Communication and Computation](README.md) · [Double-Buffered Pipeline](pipeline.md)

Identify which data block the next step needs to read, then determine which cores or ranks must wait. A barrier among local cores alone cannot establish that peers have received all their data.

## 1 Synchronization Scope

| Operation | Scope | Wait Condition |
| --- | --- | --- |
| `PipeBarrier<PIPE_ALL>` | Current core | The relevant pipelines on this core reach the barrier. Network queues require separate handling. |
| AIC and AIV flag exchange | Participating producer and consumer cores on the local rank | The specified data block has been written or the specified buffer slot has been released. |
| `CrossCoreBarrier` | Specified core group on the local rank | All participating cores in the group have reached the barrier. Idle cores must also participate as required by the protocol. |
| `qp_quiet(peer, qp)` | One queue from the local rank to a peer | All requests previously submitted to this queue have completed. Other queues and sending ranks require separate handling. |
| [WaitSource / WaitAll](../api/comm/tile/tile_hierarchical_ready.md) | Local receive buffer | The specified source or all sources have published completion flags for this round. |
| [HierarchicalBarrier](../api/comm/kernel/ascend950_hierarchical_barrier.md) | Entire communication group | Every rank has entered this barrier. |

## 2 When a Send Slot Can Be Overwritten

[QuantMatmul + AllToAll](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp) follows these steps.

1. **Wait for a free slot.** `slotReleased` is a `CrossCoreFlag` sent from AIV to its paired AIC. Each of the first two rounds takes a different slot. In later rounds, AIC cores wait for the slot's `slotReleased` signal before reusing it.
2. **Wait for data.** Each AIC core publishes progress after finishing its compute tasks for the current destination. The AIV core assigned to that destination checks the producer flags for the corresponding round and submits a PUT when the data is ready.
3. **Release the slot.** If the slot will be reused, the UDMA path waits for each QP. On the RDMA path, the transfer block waits according to the default policy. `immutableEpoch` is a `__gm__ uint32_t*` pointing to a persistent epoch value in symmetric memory. A single ordered RDMA QP can then place the flag after the data requests. Local AIV cores synchronize and signal the paired AIC cores to release the slot.
4. **Confirm reception.** The AIV cores assigned to each destination call `Notify`. Local AIV core 0 calls `WaitAll` to confirm the arrival of shards from all sources.

## 3 How a Receiver Checks That Data Is Ready

[TileHierarchicalReady](../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp) divides the workspace into three regions. Each slot occupies 64 bytes. The call sequence `epoch` must start at `1` and increase strictly. All ranks in one synchronization use the same value, and a value must not be cleared or reset to `0` across windows or Kernel launches. The workspace is zero-initialized by `aclshmem_calloc`, so passing `0` makes `0 >= 0` immediately appear ready.

| Region | Slots | Writes and Reads |
| --- | --- | --- |
| Receive flags | RankSize | Source i writes its flag to slot i on the receiving rank. Receiving cores wait by source. |
| Send flags | RankSize | The local rank prepares one flag value per destination for the network queues to send. |
| Local aggregate | 1 | One core writes the flag after checking all sources with `WaitAll`. Other cores can wait with `WaitReady`. |

The sender must ensure that a completion flag cannot overtake the corresponding data. The receiver checks whether the source's `epoch` has reached the target value.

- **MTE** waits for local writeback with the `MTE3_S` event before updating the local flag.
- **UDMA** waits for the data transfers on each QP, writes the flag through QP0, and waits for the flag transfer to complete.
- **RDMA** waits for each queue before writing the flag through QP0 in the default and multi-QP paths. Only when `qpNum == 1` and `immutableEpoch` is supplied can the flag follow the data on the same ordered queue. The caller must keep the source data and flag address valid and wait for the queue to finish before reclaiming them.

For example, when rank 1 receives a notification from rank 0, it can consume rank 0's shard according to the protocol. If it also needs rank 2's shard, it must wait for rank 2's notification or the local aggregate flag. Confirming that every rank has received all its data requires additional synchronization.

## 4 How the Barrier Synchronizes All Ranks

In [HierarchicalBarrier](../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp), execution block 0 participates on each rank. In every round, a rank sends a flag `shift` ranks forward and waits for a flag from the rank the same distance behind it. Each round must finish before the next one begins.

| Four-Rank Example | Rank 0 Sends To | Rank 0 Waits For | Arrivals Confirmed by Rank 0 |
| --- | --- | --- | --- |
| `shift = 1` | Rank 1 | Rank 3 | Ranks 0 and 3. |
| `shift = 2` | Rank 2 | Rank 2 | Rank 2 has already waited for rank 1. Together with ranks 0 and 3 from the first round, this covers all four ranks. |

With 32 ranks, the barrier takes five rounds with shifts of 1, 2, 4, 8, and 16. These arrival flag exchanges are independent of the communication rounds that partition a matrix by row.
