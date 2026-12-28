# Fused Operator Kernels

[简体中文](../../../../zh/api/dgemm/kernel/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/dgemm/kernel) · [CATCCOS API List](../../README.md) · [Template Selection Guide](../../../design/template_selection.md) · [Operator Examples](../../../operators.md)

Choose a kernel that fuses matrix multiplication with collective communication according to the order in which the two operations run.

## API List

### AllGather + MatMul

| Component | Description |
| --- | --- |
| [AllGather MatMul (Basic)](allgather_matmul.md) | Atlas A2 / Atlas A3. Gathers A by row across ranks. Each round multiplies the gathered row blocks by local B and writes the results to C in source rank order. |
| [AllGather MatMul Dequant](allgather_matmul_dequant.md) | Atlas A2 / Atlas A3. Gathers A across ranks, multiplies it by local B, and applies per-column dequantization scales before writing D. |
| [AllGather MatMul Dequant Bias](allgather_matmul_dequant_bias.md) | Atlas A2 / Atlas A3. Gathers A across ranks, multiplies it by local B, and applies bias and dequantization scales to produce C. |
| [AllGather MatMul (Shallow Fusion)](allgather_matmul_shallow_fusion.md) | Atlas A2 / Atlas A3. Gathers A through symmetric memory and multiplies it by local B to produce C. |
| [AllGather MatMul W4A4](allgather_matmul_w4a4.md) | Atlas A2 / Atlas A3. Gathers low-precision inputs from all ranks, performs 4-bit matrix multiplication, and dequantizes the accumulator C into D using per-column and per-token scales. |
| [AllGather MatMul (Gather Output)](allgather_matmul_with_gather_result.md) | Atlas A2 / Atlas A3. Gathers A by row and multiplies it by local B while retaining the gathered A for subsequent operators. |
| [AllGather MatMul (Gather Output and Local MatMul)](allgather_matmul_with_gather_result_and_local_mm.md) | Atlas A2 / Atlas A3. Computes the local row block first and retains both the gathered A and the matrix multiplication result. |
| [AllGather MatMul (Local MatMul First)](allgather_matmul_with_local_mm_opt.md) | Atlas A2 / Atlas A3. Computes the local row block from local A and B while gathering A from other ranks, then computes the remote row blocks and writes them to C. |
| [AllGather MatMul (Selectable Backend)](allgather_matmul_with_local_optional_backend.md) | Atlas A2 / Atlas A3. Gathers A through the selected communication backend, computes the local row block first, and writes the products from the other sources to C. |
| [AllGather MatMul (RDMA Write)](allgather_matmul_with_rdma_write.md) | Atlas A2 / Atlas A3. Copies the current row block of local A to local symmetric memory and writes it to other ranks over RDMA. |
| [AllGather MatMul (Remote Read)](allgather_matmul_with_remote_read.md) | Atlas A2 / Atlas A3. Stages local A in symmetric memory, reads data from each source rank, and multiplies the gathered A by local B. |
| [AllGather MatMul (Remote Read and Local MatMul)](allgather_matmul_with_remote_read_local_mm_opt.md) | Atlas A2 / Atlas A3. Computes the local row block while reading A from other ranks, then fills the remaining row blocks of C in source rank order. |
| [AllGather MatMul (MTE)](ascend950_allgather_matmul.md) | Ascend 950PR&950DT series products. Gathers row blocks of A over MTE, multiplies them by local B, and concatenates the results in C in source rank order. |
| [AllGather MatMul (Selectable Backend)](ascend950_allgather_matmul_with_local_optional_backend.md) | Ascend 950PR&950DT series products. Supports a choice of SHMEM or HCOMM backends for gathering. |
| [AllGather MatMul (UDMA)](ascend950_allgather_matmul_with_udma.md) | Ascend 950PR&950DT series products. Copies local A to symmetric memory while writing it to other ranks over UDMA, then multiplies the gathered A by local B. |
| [MX AllGather MatMul](mx_allgather_matmul.md) | Ascend 950PR&950DT series products. Gathers A and its MX scales together, multiplies using local B and its scales, and writes C in source rank order. |

### AllToAll and Matrix Multiplication

| Component | Description |
| --- | --- |
| [AllToAll MatMul (FP16)](ascend950_alltoall_matmul.md) | Ascend 950PR&950DT series products. Distributes A by row and uses the shards from each source for matrix multiplication. |
| [AllToAll MatMul (BF16 / MXFP8)](ascend950_alltoall_matmul_fused.md) | Ascend 950PR&950DT series products. Exchanges input windows and accumulates the products of K shards from each source. |
| [MXFP8 AllToAll MatMul Split K](ascend950_alltoall_matmul_split_k_urma.md) | Ascend 950PR&950DT series products. Computes the local shard first and accumulates the products of remote shards in L0C. |
| [MXFP8 AllToAll MatMul Split K (Local Atomic Add)](ascend950_alltoall_matmul_split_k_urma_local_atomic.md) | Ascend 950PR&950DT series products. Writes the local shard's product first and accumulates the other products using FP16 atomic addition. |
| [MatMul AllToAll](ascend950_matmul_alltoall.md) | Ascend 950PR&950DT series products. Multiplies local A by B and partitions the product evenly among destinations along M. |
| [MXFP8 MatMul AllToAll (Slice M)](ascend950_matmul_alltoall_mx_slice_m.md) | Ascend 950PR&950DT series products. Splits the product evenly along M. Each receiver concatenates the row blocks in source rank order. |
| [MXFP8 MatMul AllToAll (Slice N)](ascend950_matmul_alltoall_mx_slice_n.md) | Ascend 950PR&950DT series products. Splits the product evenly along N. AIC cores write the local column block directly to the output. |
| [QuantMatmul AllToAll](ascend950_quant_matmul_alltoall.md) | Ascend 950PR&950DT series products. Multiplies MX or BF16 matrices, distributes the result by column, and concatenates the received rows in source rank order. |

### Grouped Matrix Multiplication and Expert Routing

| Component | Description |
| --- | --- |
| [AllToAllV GMM Dequant](alltoallv_gmm_dequant_v2.md) | Atlas A2 / Atlas A3. Gathers inputs from all ranks according to each expert's token count, performs grouped matrix multiplication, and dequantizes the result for the subsequent activation. |
| [AllToAllV GMM](alltoallv_gmm_v2.md) | Atlas A2 / Atlas A3. Gathers inputs according to the number of tokens each rank sends to local experts and multiplies them by the local weights in expert groups. |
| [AllToAllV Grouped MatMul](alltoallv_grouped_matmul.md) | Atlas A2 / Atlas A3. Gathers variable numbers of tokens from all ranks according to expert routing and performs local grouped matrix multiplication. |
| [AllToAll GMM](ascend950_alltoall_gmm.md) | Ascend 950PR&950DT series products. Reads MXFP8 tokens and scales from each source, reorders them by local expert, and computes the grouped MoE up-projection. |
| [AllToAllV Grouped MatMul](ascend950_alltoallv_grouped_matmul.md) | Ascend 950PR&950DT series products. Receives tokens from all ranks according to expert routing, waits for the current block to become ready, and performs local grouped matrix multiplication. It writes C by expert and source rank. |
| [GMM AllToAll](ascend950_gmm_alltoall.md) | Ascend 950PR&950DT series products. Performs grouped matrix multiplication on each expert's quantized SwiGLU results and sends the down-projection results back to the source ranks. |
| [GMM AllToAllV](gmm_alltoallv_v2.md) | Atlas A2 / Atlas A3. Performs grouped matrix multiplication by local expert and returns each group's results to the destinations according to their respective token counts. |
| [Grouped MatMul AllToAllV](grouped_matmul_alltoallv.md) | Atlas A2 / Atlas A3. Performs grouped matrix multiplication by local expert, returns results according to each rank's token count, and stores them in C in global expert ID order. |
| [MX Grouped MatMul AllToAllV](grouped_matmul_alltoallv_mx.md) | Ascend 950PR&950DT series products. Performs grouped matrix multiplication by local expert using MX inputs and their scales, then returns the results according to the token distribution. |
| [Grouped MatMul AllToAllV (Small M)](grouped_matmul_alltoallv_small_m.md) | Atlas A2 / Atlas A3. Targets workloads in which each expert receives few rows. |
| [Grouped MatMul AllToAllV (TLA)](grouped_matmul_alltoallv_tla.md) | Atlas A2 / Atlas A3 and Ascend 950PR&950DT series products. Computes the product for each expert group. |
| [MX AllToAllV Grouped MatMul](mx_alltoallv_group_matmul.md) | Ascend 950PR&950DT series products. Exchanges quantized inputs and their MX scales according to the token distribution across experts, then performs grouped matrix multiplication with the local expert weights. |

### MatMul + AllReduce / ReduceScatter

| Component | Description |
| --- | --- |
| [MatMul AllReduce](matmul_allreduce.md) | Atlas A2 / Atlas A3. Computes the local product, reduces the shards with ReduceScatter, and uses AllGather to obtain the full result D on each rank. |
| [MatMul AllReduce (Shallow Fusion)](matmul_allreduce_shallow_fusion.md) | Atlas A2 / Atlas A3. Computes the local matrix product. The communication stage uses ready flags to trigger AllReduce. |
| [MatMul Dequant ReduceScatter Write](matmul_dequant_reduce_scatter_write.md) | Atlas A2 / Atlas A3. Computes and dequantizes the local product and writes the corresponding row blocks to each destination. Each rank retains one row shard after reduction. |
| [MatMul ReduceScatter](matmul_reduce_scatter.md) | Atlas A2 / Atlas A3. Computes the local product and reduces the partial results across ranks by row shard. |
| [MX MatMul ReduceScatter](matmul_reduce_scatter_mx_tla.md) | Ascend 950PR&950DT series products. Computes local products using MX group scales, partitions them by row, and reduces contributions from all sources. Each rank keeps only its own shard. |
| [MatMul ReduceScatter (Shallow Fusion)](matmul_reduce_scatter_shallow_fusion.md) | Atlas A2 / Atlas A3. Assigns reduction destinations by row and reduces the local products across ranks as blocks along N become ready. |
| [MatMul ReduceScatter (TLA)](matmul_reduce_scatter_tla.md) | Ascend 950PR&950DT series products. Uses TLA layouts and a scheduler to locate local product blocks, partitions row blocks by destination rank, and reduces the partial sums from all sources into D. |
| [MatMul ReduceScatter (UDMA)](matmul_reduce_scatter_udma_tla.md) | Ascend 950PR&950DT series products. Computes the local product and schedules local copies and remote UDMA transfers separately. Each rank keeps only its own row shard after reduction. |

## API Breakdown

The kernels are in `Catccos::DGemm::Kernel`. In [`QuantMatmulAllToAll`](ascend950_quant_matmul_alltoall.md), for example, the host prepares the matrices and symmetric memory, AIC cores compute the product, and AIV cores send the column blocks needed by other ranks. Each kernel's reference page describes its template parameters and how to launch it.

| Member | Role |
| --- | --- |
| [`BlockMmad_`, `BlockMmadScheduler_`](ascend950_quant_matmul_alltoall.md#template-parameters) | The scheduler assigns matrix blocks to AIC cores. The compute block performs matrix multiply-accumulate operations according to the input types and layouts. |
| [`BlockComm_`, `CommScheduler_`](ascend950_quant_matmul_alltoall.md#template-parameters) | The scheduler assigns a destination rank and a link to each active AIV core. The communication block transfers the data over that link. |
| [`IsQuantized_`](ascend950_quant_matmul_alltoall.md#template-parameters) | Set to `true` to read MX data and its scales or `false` to use BF16 inputs. |
| [`Arguments`](ascend950_quant_matmul_alltoall.md#kernel-parameters) | The host supplies matrix shapes, rank indices, communication groups, round settings, and data addresses. |
| [`GetWorkspaceSize()`](ascend950_quant_matmul_alltoall.md#constraints) | Returns the size of the separate workspace in bytes. This example returns 0. Reserve space in symmetric memory for the send slots, output, and completion flags. |
| [`ToUnderlyingArguments()`, `Params`](ascend950_quant_matmul_alltoall.md#kernel-parameters) | Converts `Arguments` to device-side `Params` and computes the number of rows per round and the addresses of the buffers. |
| [`operator()<AscendC::AIC>`](ascend950_quant_matmul_alltoall.md#class-template-overview) | Writes the local shard directly to Y and the shards for other ranks to the current send slot. |
| [`operator()<AscendC::AIV>`](ascend950_quant_matmul_alltoall.md#class-template-overview) | Sends each column block after computation finishes. Notifies the AIC cores when the send slot can be reused, then aggregates completion flags from all sources. |

The direction of data flow determines which operation must wait. [AllGather + MatMul](allgather_matmul_with_local_mm_opt.md) computes the local row block first and processes the other row blocks as their inputs arrive. In the example above, an AIV core must wait for the AIC cores to compute a destination's column block before sending it.

## Template Selection Guide

For AllGather + MatMul, identify the outputs needed by subsequent operators, then select an implementation for your platform.

- **Only the product C is needed.** On Atlas A2 / Atlas A3, use the [local-first variant](allgather_matmul_with_local_mm_opt.md) to start computing with local A while receiving the other row blocks.
- **A later operator also needs the full A.** On Atlas A2 / Atlas A3, use the [variant that retains the gathered A](allgather_matmul_with_gather_result_and_local_mm.md). The host must provide separate output buffers for A and C.
- **Gathering A on Ascend 950PR&950DT series products.** Choose [MTE](ascend950_allgather_matmul.md) or [UDMA](ascend950_allgather_matmul_with_udma.md) according to the available links. For inputs with MX scales, use the [variant that gathers both data and scales](mx_allgather_matmul.md).
