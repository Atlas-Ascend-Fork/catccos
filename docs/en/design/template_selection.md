# Template Selection Guide

[简体中文](../../zh/design/template_selection.md)

[Documentation](../../README_en.md) · [CATCCOS API Reference](../api/README.md) · [Operator List](../operators.md)

First determine which output each rank needs, then choose a kernel. Check the [operator list](../operators.md) for the processor, data types, and transport. Open the corresponding example's `*_device.h` to see how its templates fit together.

## 1 Choosing a Kernel by Input and Output

Find the operator by output layout, then check which processors support the template. Atlas A2 / Atlas A3 denotes Atlas A2 series products and Atlas A3 series products. Ascend 950PR&950DT series products uses the product-family name directly. `RankSize` is the total number of participating ranks. In examples that compute first and then distribute the result, `[M, N]` is the shape of the product on each rank and K is the shared dimension of the matrix multiplication.

| What Each Rank Needs | Recommended Kernel | Selection Criteria |
| --- | --- | --- |
| Multiply A from all ranks by local B | AllGather + MatMul ([Atlas A2 / Atlas A3](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) · [Ascend 950PR&950DT series products](../api/dgemm/kernel/ascend950_allgather_matmul.md)) | Gather A by row. On the Ascend 950PR&950DT series products, choose [MX AllGather + MatMul](../api/dgemm/kernel/mx_allgather_matmul.md) if you also need to gather MX scales. |
| Exchange inputs and accumulate products from all ranks along K | [AllToAll + MatMul, Split K](../api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.md) (Ascend 950PR&950DT series products) | Compute the local K shard first, then accumulate the products of the remaining shards as they arrive. |
| Take a contiguous set of **rows** from each rank after multiplication | [MatMul + AllToAll](../api/dgemm/kernel/ascend950_matmul_alltoall.md) (Ascend 950PR&950DT series products) | Each source contributes `M / RankSize` rows and all N columns. Concatenating by source rank gives an output of shape `[M, N]`. |
| Take a contiguous set of **columns** from each rank after multiplication | [QuantMatmul + AllToAll](../api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) (Ascend 950PR&950DT series products) | Each source contributes all M rows and `N / RankSize` columns. Concatenating by source rank gives an output of shape `[M × RankSize, N / RankSize]`. |
| Add the products from all ranks and retain part of the sum | MatMul + ReduceScatter ([Atlas A2 / Atlas A3](../api/dgemm/kernel/matmul_reduce_scatter.md) · [Ascend 950PR&950DT series products](../api/dgemm/kernel/matmul_reduce_scatter_tla.md)) | Add elements at matching positions. On the Atlas A2 / Atlas A3, choose [MatMul + AllReduce](../api/dgemm/kernel/matmul_allreduce.md) if every rank needs the full result. |
| Gather a variable number of tokens per expert before computation | AllToAllV + Grouped MatMul ([Atlas A2 / Atlas A3](../api/dgemm/kernel/alltoallv_grouped_matmul.md) · [Ascend 950PR&950DT series products](../api/dgemm/kernel/ascend950_alltoallv_grouped_matmul.md)) | Use the expert count table to determine the start and length of each segment. To compute before sending, choose [Grouped MatMul + AllToAllV](../api/dgemm/kernel/grouped_matmul_alltoallv_tla.md). |
| Exchange only matrices and scales | [Hierarchical AllToAll](../api/comm/kernel/ascend950_hierarchical_alltoall.md) (Ascend 950PR&950DT series products) | Configure separate layouts and transfer blocks for data and scales. Both share a communication scheduler. |

When an operator has multiple implementations, see the [AllGather + MatMul selection example](../api/dgemm/kernel/README.md#template-selection-guide).

## 2 Choosing Blocks and Tiles by Task

| Decision | Recommended Components |
| --- | --- |
| Which output block does each compute core handle? | Use [GemmBlockSwizzleAllGatherMesh](../api/dgemm/block/block_swizzle_allgather.md) for computation after gathering. For Split K, use the [K-shard scheduler](../api/dgemm/block/block_swizzle_alltoall_matmul_k_split.md) to order traversal along M and N. The [compute block](../api/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.md) maps K shards to source ranks. |
| How do communication cores divide the work? | Use [BlockCommSwizzle](../api/comm/block/comm_block_swizzle.md) to distribute blocks of a regular matrix. Use [HierarchicalCommSwizzle](../api/comm/block/comm_block_hierarchical_swizzle.md) to select a link by destination rank. |
| How does a block move between ranks? | For a fixed MTE or UDMA transport, use the [remote copy block](../api/comm/block/comm_block_remote_copy.md). See [TileRemoteCopy](../api/comm/tile/tile_remote_copy.md) for the transfer direction. For RDMA on Atlas A2, use the [RDMA copy block](../api/comm/block/comm_block_rdma_copy.md). To switch links by peer, use the [hierarchical copy block](../api/comm/block/comm_block_hierarchical_copy.md). |
| How much data must arrive before work can continue? | Use [TileHierarchicalReady](../api/comm/tile/tile_hierarchical_ready.md) to wait for one source or all sources. Use [TilePeerProgress](../api/comm/tile/tile_peer_progress.md) to wait for a particular level of progress. See [HierarchicalBarrier](../api/comm/kernel/ascend950_hierarchical_barrier.md) when every rank must reach the same stage. |
| Does the output require precision conversion or activation? | Select quantization, dequantization, or SwiGLU from the [epilogue blocks](../api/epilogue/block/README.md). |

**Implementation guides** · [Compute Blocks and Prefetching](../api/dgemm/block/README.md#template-selection-guide) · [Communication Policies and Transfer Blocks](../api/comm/block/README.md#template-selection-guide) · [Transfer Direction and Wait Scope](../api/comm/tile/README.md#template-selection-guide)

## 3 Two-Rank Example · QuantMatmul + AllToAll

On Ascend 950PR&950DT series products, two ranks each compute a product of shape `[769, 1024]`. Rank 0 takes the left 512 columns of both products and rank 1 takes the right 512 columns. Each rank obtains an output of shape `[1538, 512]`. Each source's data occupies a separate region, so no addition is required.

The [device configuration](../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h) combines the templates in the following order.

1. **Choose the compute block.** For MXFP8 and MXFP4, use the [`MmadMx` policy](../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h#L58) with `PackedMxTileCopyTla` to transfer matrices and scales. BF16 uses `MmadPingpong` without MX scales.
2. **Choose the communication block.** AIC cores write the local column block directly to the output. [`HierarchicalCommSwizzle`](../api/comm/block/comm_block_hierarchical_swizzle.md) assigns a destination rank to each active AIV core and selects UDMA or RDMA by group for remote peers. [`CommBlock`](../api/comm/block/comm_block_hierarchical_copy.md#commblock) sends the corresponding column block over the specified link. Verify UDMA connectivity within each group as described in [Transports and Rank Groups](transport.md).
3. **Choose synchronization points.** [Before reusing a send slot](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L695), the UDMA path waits for each queue and the RDMA path waits in the transfer block. Local AIV cores synchronize and notify the AIC cores that they can overwrite the old slot. Finally, AIV core 0 calls [`WaitAll`](../api/comm/tile/tile_hierarchical_ready.md#waitall) to wait for completion flags from all sources on the local rank. See [Double-Buffered Pipeline](pipeline.md) and [Synchronization](synchronization.md).

Here `RankSize = 2` and `N / RankSize = 512`. The column count is a multiple of both 256 for the MX path and 128 for the BF16 path. The [example README](../../../examples/ascend950_quant_matmul_alltoall/README_en.md) lists all constraints and illustrates the communication rounds.

## 4 From Templates to Invocation

- **Template parameters** select types, layouts, block sizes, and communication policies at compile time. When replacing a block, check that its input and output types match the adjacent stages.
- **Kernel parameters** supply shapes, rank indices, pointers, and workspace at runtime. If the implementation provides both `Arguments` and `Params`, the host constructs `Arguments` and the kernel's conversion function generates the device-side `Params`.

`GetWorkspaceSize` in [DeviceDGemm](../api/dgemm/device/device_dgemm.md) reports only the separate workspace size. The query [returns 0 for QuantMatmul + AllToAll](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L444). The host still needs [`SymLayout::TotalBytes`](../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L462) to size the symmetric region. Once the memory is ready, call [`Initialize` and `Run`](../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L330) to launch the operator.
