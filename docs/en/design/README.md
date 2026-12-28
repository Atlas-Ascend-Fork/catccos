# Fusing Communication and Computation

[简体中文](../../zh/design/README.md)

[Documentation](../../README_en.md) · [Operator List](../operators.md) · [CATCCOS API Reference](../api/README.md)

## Design by Layer

In AllGather + MatMul, rank 0 starts matrix multiplication with its local A while receiving A from rank 1. As soon as the first remote rows arrive, the compute cores can process them while the communication cores receive the next batch.

| Layer | Responsibilities | Where to Start |
| --- | --- | --- |
| Host | Determines input shapes, rank indices, and communication groups. Allocates data buffers and symmetric memory. | [Assembly and Launch](../operators/implementation_patterns.md) |
| Device | Converts launch arguments to kernel parameters and submits work to the specified stream. | [DeviceDGemm](../api/dgemm/device/device_dgemm.md) |
| Kernel | Divides the data into rounds, orders computation and communication, and manages buffer slots. | [AllGather MatMul](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) |
| Block | Assigns matrix blocks and peers to cores and executes individual compute or communication blocks. | [Compute Scheduling](../api/dgemm/block/block_swizzle_allgather.md) · [Communication Scheduling](../api/comm/block/comm_block_swizzle.md) |
| Tile | Performs a single transfer or computation within a block. MTE transfers require on-core buffer management. | [TileRemoteCopy](../api/comm/tile/tile_remote_copy.md) |
| Foundations | Uses CATLASS to describe tensors and matrix multiplication and backends such as SHMEM to access peer memory. | [Communication Backends](../api/arch/README.md) · [Distributed Coordinates](../api/dist_coord.md) |

## Design Topics

- [Template Selection Guide](template_selection.md) helps you find reusable templates by input, output, and communication direction.
- [Transports and Rank Groups](transport.md) explains which ranks supply and receive data and which links carry it.
- [Swizzle Strategies](swizzle.md) explains how each core finds its blocks and their starting positions in the original matrix.
- [Double-Buffered Pipeline](pipeline.md) shows how transfers and computation overlap across rounds.
- [Synchronization](synchronization.md) explains when to wait for a core, the local rank, a peer, or all ranks.

## Terminology

| Term | Meaning |
| --- | --- |
| rank / RankSize | A rank is an index in a communication group in the range `[0, RankSize)`. The examples typically use one process per device, so RankSize is the total number of participating devices. |
| AIC / AIV | AIC cores perform matrix multiplication. AIV cores can perform vector operations, move data, and control communication. The kernel assigns their roles. |
| GM / UB | GM is device global memory. UB is temporary storage local to an AIV core. Another core cannot use it directly as its own buffer. |
| Dense / MoE | Dense refers to a dense model. A mixture-of-experts (MoE) model routes tokens to selected experts. Each expert may receive a different number of rows. |
| Symmetric memory | Communication memory that participating ranks allocate in the same order and access at matching offsets. The communication backend translates each offset to the actual peer address. |
