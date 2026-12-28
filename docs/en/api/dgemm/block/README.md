# Matrix Multiplication Blocks

[简体中文](../../../../zh/api/dgemm/block/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/dgemm/block) · [CATCCOS API List](../../README.md) · [Template Selection Guide](../../../design/template_selection.md) · [Operator Examples](../../../operators.md)

These blocks assign compute tasks by matrix shape or expert token count, select MatMul policies, and control prefetching and writeback.

## API List

### Partitioning and Scheduling

| Component | Description |
| --- | --- |
| [AllToAllVAllGatherProblemShape](../alltoallv_allgather_problem_shape.md) | Queries tokens sent locally to each expert and tokens received from each rank by local experts, indexed by rank and expert ID. |
| [BlockMmadSchedulerAllToAllVAllGather](block_scheduler_alltoallv_allgather.md) | Schedules block-level computation for AllToAllV Grouped MatMul on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products. |
| [BlockMmadSchedulerReduceScatterAllToAllV](block_scheduler_reducescatter_alltoallv.md) | Schedules block-level computation for Grouped MatMul AllToAllV on Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products. |
| [GemmBlockSwizzleAllGatherMesh](block_swizzle_allgather.md) | Maps compute tasks to source ranks and matrix block coordinates. |
| [GemmBlockSwizzleAllToAllMatmulKSplit](block_swizzle_alltoall_matmul_k_split.md) | Partitions compute blocks for MXFP8 AllToAll MatMul Split K on Ascend 950PR&950DT series products. |

### Matrix Multiply-Accumulate

| Component | Description |
| --- | --- |
| [MmadAtlasA2PingpongOptionalBias](../dispatch_policy.md) | Selects a double-buffered MatMul implementation with optional bias. |
| [BlockMmadMxAllToAllMatmulKSplit / BlockMmadBf16AllToAllMatmulKSplit](block_mmad_mx_alltoall_matmul_k_split.md) | Accumulates MX or BF16 K slices by source rank on Ascend 950PR&950DT series products. |
| [BiasFixpipeBlockMmad](block_mmad_pingpong_bias_fixpipe.md) | Performs double-buffered MatMul with bias and writes back results. |
| [BlockMmad (Optional Bias)](block_mmad_pingpong_optional_bias.md) | Performs block multiply-accumulate with optional bias for MatMul Dequant ReduceScatter Write on Atlas A2 and Atlas A3. |
| [FixpipeBlockMmad (Async Writeback)](block_mmad_preload_async_fixpipe.md) | Prefetches blocks and writes results asynchronously for Dispatch GMM Dequant SwiGLU on Atlas A2 and Atlas A3. |
| [FixpipeBlockMmad (Preload)](block_mmad_preload_fixpipe.md) | Prefetches the next block during MatMul and writes results through Fixpipe. |
| [BlockMmadTlaDynamic](block_mmad_preload_tla_dynamic.md) | Prefetches the next matrix block based on actual block shape and performs multiply-accumulate. |

### Data Transfers

| Component | Description |
| --- | --- |
| [CopyGmToL1](copy_gm_to_l1.md) | Aligns a 1D vector to 32 bytes and copies it from GM to L1. |
| [CatccosCopyL0CToGm](copy_l0c_to_gm.md) | Dequantizes L0C results per channel and writes them to row-major GM on Atlas A2. |

## API Breakdown

The AllGather scheduler and Split K compute block below are in `Catccos::DGemm::Block`. The kernel finds a task for the current core, then reads A and B and writes results using the actual block size.

### Locating Compute Blocks

| Key Member | Behavior |
| --- | --- |
| [`GetCoreLoops()`](block_swizzle_allgather.md#api-index) | The AllGather scheduler returns the total task count. Each core starts at its own task ID and advances by the participating core count. |
| [`GetBlockCoord()`](block_swizzle_allgather.md#api-index), [`GetBlockOffset()`](block_swizzle_allgather.md#api-index) | Both take a linear task ID. The first returns block coordinates and source rank. The second returns the block origin in the matrix. |
| [`GetActualBlockShape()`](block_swizzle_allgather.md#api-index) | Takes block coordinates and returns the actual size within matrix bounds for partial block computation. |
| [`UpdateCommContext()`](block_scheduler_alltoallv_allgather.md#api-reference), [`UpdateMmadContext()`](block_scheduler_alltoallv_allgather.md#api-reference) | AllToAllV Grouped MatMul updates the available token range by round, then selects the MatMul row interval by local expert and source rank. |

### Running Multiply-Accumulate Operations and Transfers

| Key Member | Behavior |
| --- | --- |
| [`SourceRank()`](block_mmad_mx_alltoall_matmul_k_split.md#api-reference), [`SourceKOffset()`](block_mmad_mx_alltoall_matmul_k_split.md#api-reference) | Split K finds the rank owning each slice in source order and maps logical K coordinates to their positions in the full K dimension. |
| [`FixpipeBlockMmad::operator()`](block_mmad_preload_async_fixpipe.md#api-reference), [`SynchronizeBlock()`](block_mmad_preload_async_fixpipe.md#api-reference) | The asynchronous writeback variant queues K slices for prefetch. Finally, it processes the remaining multiply-accumulate tasks in this core's queue and starts writeback. |
| [`Catlass::Gemm::Block::BlockMmad`](block_mmad_pingpong_optional_bias.md#api-reference) | The optional bias specialization takes A, B, C, bias, and actual block size. A non-null bias address adds bias by column during accumulator initialization. |
| [`CopyGmToL1`](copy_gm_to_l1.md#api-reference), [`CatccosCopyL0CToGm`](copy_l0c_to_gm.md#api-reference) | Both are in `Catlass::Gemm::Tile`. The first reads a 1D vector into L1. The second dequantizes accumulators with per-channel scales and writes them to GM. |

## Template Selection Guide

- **Prefetching the next block**. Use [FixpipeBlockMmad](block_mmad_preload_fixpipe.md) for template-defined block shapes. Use [BlockMmadTlaDynamic](block_mmad_preload_tla_dynamic.md) for runtime L1 shapes with TLA tensors.
- **Bias**. See [BiasFixpipeBlockMmad](block_mmad_pingpong_bias_fixpipe.md) to add bias during multiply-accumulate and dequantize per channel at writeback. MatMul Dequant ReduceScatter Write uses a [BlockMmad specialization](block_mmad_pingpong_optional_bias.md) for optional bias.
- **Accumulating K slices by source rank**. On Ascend 950PR&950DT series products, the [Split K compute block](block_mmad_mx_alltoall_matmul_k_split.md) selects MX or BF16 by input type.
