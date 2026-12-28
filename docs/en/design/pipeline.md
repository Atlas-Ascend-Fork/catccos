# Double-Buffered Pipeline

[简体中文](../../zh/design/pipeline.md)

[Fusing Communication and Computation](README.md) · [Synchronization](synchronization.md)

Double buffering lets the producer use one slot while the consumer uses the other. Round `r` selects slot `r % 2`. Before round 2 overwrites slot 0, the producer must confirm that the consumer has finished reading the data from round 0.

![AIC writes alternate with AIV sends. The same slot is reused two rounds later.](../images/pipeline.svg)

Row, column, and round indices in the diagrams start at 0. The interval `[a, b)` includes a and excludes b. Colors identify source ranks. Cell heights illustrate the partitions and are not to scale.

## 1 AllGather + MatMul

[Run the example](../../../examples/allgather_matmul/README_en.md) · [Kernel parameters](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) · [Source](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp)

Each of two ranks holds `Aᵢ [1024, 256]` and `Bᵢ [256, 1024]`. Rank 0 multiplies both input matrices A by its local B₀ to produce `C₀ [2048, 1024]`. AIV cores write local A to the peer. AIC cores read either local A or the received A.

![Rank 0 processes its local input first and then the remote input gathered in three rounds.](../images/allgather_matmul.svg)

With `M0 = 128` and `commInterval = 3`, each round gathers up to 384 rows. `M0` is the row count of the M dimension in the L1 Tile Shape. The `QMMA_OPT_COMM_INTERVAL=2` environment variable explicitly sets `commInterval=2` for the QuantMatmul + AllToAll example. On rank 0, AIC cores can process the 1024 local rows while AIV cores transfer the data needed by the peer. The table shows how the rows of A₁ received by rank 0 produce the second half of C₀.

| Round | Receive Slot | Rows of A₁ | Rows Written to C₀ |
| --- | --- | --- | --- |
| 0 | 0 | `[0, 384)` | `[1024, 1408)` |
| 1 | 1 | `[384, 768)` | `[1408, 1792)` |
| 2 | 0 | `[768, 1024)` | `[1792, 2048)` |

Before reusing a slot, AIV cores wait for `flagAicFinishStore` and synchronize across ranks before writing. These identifiers retain CATLASS historical names. In this operator, `flagAivFinishCompute` means that AIV has completed and synchronized the round's transfers, while `flagAicFinishStore` means that AIC has consumed the receive slot.

## 2 QuantMatmul + AllToAll

[Run the example](../../../examples/ascend950_quant_matmul_alltoall/README_en.md) · [Kernel parameters](../api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) · [Source](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp)

Each of two ranks computes `[769, 256] × [256, 1024]`. The left 512 columns of each product belong to rank 0 and the right 512 columns belong to rank 1. Each rank receives 769 rows from each source, producing `Y [1538, 512]`.

![Both ranks process four row blocks of A, split the products by destination column, and write the received rows to Y.](../images/quant_matmul_alltoall.svg)

To illustrate the final partial block, this example uses MXFP8 and explicitly sets `QMMA_OPT_COMM_INTERVAL=2`. With `M0 = 128`, each round processes up to 256 rows. By default, the host selects the communication interval based on M.

| Round | Send Slot | Rows of Aᵢ | Rows of Y from Rank 0 | Rows of Y from Rank 1 |
| --- | --- | --- | --- | --- |
| 0 | 0 | `[0, 256)` | `[0, 256)` | `[769, 1025)` |
| 1 | 1 | `[256, 512)` | `[256, 512)` | `[1025, 1281)` |
| 2 | 0 | `[512, 768)` | `[512, 768)` | `[1281, 1537)` |
| 3 | 1 | `[768, 769)` | `[768, 769)` | `[1537, 1538)` |

AIC cores write the local shard directly to Y and the remote shard to the send slot. The AIV core assigned to a peer can send its shard as soon as the shard is ready. Two rounds later, the kernel reuses the send slot while Y retains all results.

## 3 Choosing the Buffer

| Operator | Slot Writer | Slot Reader | When the Slot Can Be Reused |
| --- | --- | --- | --- |
| AllGather + MatMul | AIV cores on the sender | AIC cores on the receiver | Local AIC cores have finished reading and all ranks have synchronized before the next write. |
| QuantMatmul + AllToAll | Local AIC cores | Communication initiated by local AIV cores | The corresponding queues have stopped reading the slot and the local AIV cores have synchronized and signaled its release. |

Both slots reside in device global memory. `UB_STAGES` independently controls the number of on-core UB buffering stages.
