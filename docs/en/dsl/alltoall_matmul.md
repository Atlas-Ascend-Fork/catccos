# Fused AllToAll-Matmul on Ascend 950

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [Source](../../../python/tla_dist_dsl/examples/fusion_ops/alltoall_matmul.py) · [简体中文](../../zh/dsl/alltoall_matmul.md)

## Overview

AllToAll-Matmul uses the TLA Dist DSL to overlap AllToAll communication and matrix multiplication in a single MIX kernel. Ranks exchange shards of A in row windows. Each rank multiplies the current shard by the corresponding rows of its local weight matrix B while subsequent shards are in transit. The kernel supports BF16 and MXFP8 inputs, accumulates partial products along K in FP32, and writes the result C in BF16.

## Inputs and output

Let `P` be the number of ranks and `L = K / P` the width of one shard. Each rank holds the following tensors.

| Tensor | Shape | Data type | Layout |
| --- | --- | --- | --- |
| Input A | `[P × M, L]` | BF16 or MXFP8 | Row-major |
| Weight B | `[K, N]` | Same as A | Column-major |
| Output C | `[M, N]` | BF16 | Row-major |

Source rank `s` splits A into `P` shards of `M` rows each. Destination rank `d` uses shard `d` from each source. It multiplies the shard from `s` by `L` rows of B starting at row `s × L`. The formula uses zero-based indices, `@` for matrix multiplication, and dequantized values for MXFP8.

```text
C_d = BF16(Σ_{s=0}^{P-1} A_s[d*M : (d+1)*M, :] @ B_d[s*L : (s+1)*L, :])
```

### Parameter constraints

- `P` must be 2, 4, 8, 16, or 32. The dimensions must be positive, `N` must be a multiple of 16, and `K` must be divisible by `P`.
- `--window-rows` defaults to 512 and must be a positive multiple of 256. `--ring-slots` defaults to 4 and must be at least 2.
- BF16 supports any positive integer `L`. The shard of A and the corresponding segment of B use the actual extent `L` along K.
- MXFP8 requires `L` to be a multiple of 64. Every 32 E4M3 elements along K share an E8M0 scale. A travels with its scales, while B and its scales stay local.
- The row count of A and the individual element counts of B, C, and the receive ring must each be below `2^31`.

## How the kernel works

### Windowed communication

The kernel splits each shard into windows along M. Each receive slot holds a window from each of the `P - 1` remote sources. Cube cores (AICs) read the local shard directly from A.

Vector cores (AIVs) 0 through `P - 1` handle one destination each, skipping the local rank. This leaves `P - 1` active senders. AIV `P` coordinates slot reuse. The launch requires at least `P + 1` AIVs per device and supports up to 128 AICs.

On a single node, the default transport is UDMA. Use `--group-size 0` to select MTE. On multiple nodes, ranks use UDMA within a node and RDMA between nodes.

### Tiled matrix multiplication

For each output tile, the AIC processes its local shard of A first, then processes remote shards in ascending order of source rank. It accumulates the partial products in L0C in FP32 and writes the tile once in BF16.

#### L1 and L0 tile sizes

Tile sizes are listed in M × N × K order. BF16 handles a partial last K tile in each shard. For MXFP8, the L1 tile width along K is the largest of 256, 128, and 64 that divides `L`. The L0 tile width along K is capped at 128.

| Input | Shard width | L1 tile | L0 tile |
| --- | --- | --- | --- |
| BF16 | Any positive integer `L` | 256 × 256 × 128 | 256 × 256 × 64 |
| MXFP8 | `L` divisible by 256 | 256 × 256 × 256 | 256 × 256 × 128 |
| MXFP8 | `L` divisible by 128 but not 256 | 256 × 256 × 128 | 256 × 256 × 128 |
| MXFP8 | `L` divisible by 64 but not 128 | 256 × 256 × 64 | 256 × 256 × 64 |

Each operand uses three L1 buffers and two L0 buffers with separate transfer events. An AIC can prefetch B while waiting for remote A and load the next K tile while computing the current one. For MXFP8, one load can fetch scales for several consecutive K tiles. Each tile reads its scales at the corresponding offset.

The kernel distributes output tiles across AICs in round-robin order. When N is a multiple of 256, it evaluates final-window partitions in units of 16 rows before entering the window loop. It chooses the partition with the lowest peak cumulative workload across cores without increasing the maximum number of matrix multiplications per core.

### Window synchronization and slot reuse

Tickets start at 1 and increase across launches. A window uses slot `(ticket - 1) % S`, where `S` is the number of slots. Before a launch that would exceed `2^32 - 1`, the host clears the control buffer and resets the ticket sequence.

| Signal | Producer | Meaning |
| --- | --- | --- |
| `Ready[s]` | Sender on rank `s` | The destination can read this shard and its scales. |
| `Done[i]` | AIC `i` on the destination | The core publishes the ticket once MTE2 finishes reading the window inputs. Idle cores report completion immediately. |
| `Frontier` | Destination coordinator | The coordinator advances by one when every remote source satisfies `Ready[s] >= Frontier + 1`. |
| `Free` | Destination coordinator | The minimum of `Frontier` and all `Done` values. Slots through this ticket can be reused. |

Each transport ensures that the destination can read the window data when it sees `Ready`.

- **UDMA** [batches each window](rma.md#submitstate) on QP0 for the destination. The sender stages A and any scales with `DEFER + RO`, then writes `Ready` with `SUBMIT + SO`. [Strong ordering](rma.md#udmaopconfig) ensures the data writes complete before the destination sees `Ready`. The sender calls `quiet` once after submission before reusing its local `Ready` buffer.
- **RDMA** uses MTE to stage the shard and any scales in a local transmit slot (TX). The sender writes the data and then `Ready` on the same RDMA QP0. It checks that the previous transfer has completed before reusing the local transmit slot.
- **MTE** writes the shard and any scales directly to the destination's receive slot. The sender publishes `Ready` once the data is visible to the destination.

`Ready` controls when an AIC can read a shard, and `Free` controls when a sender can reuse a receive slot.

- On its first access to remote source `s` in a window, each AIC waits for **`Ready[s] >= ticket`** without waiting for other sources.
- When `ticket > S`, the sender checks that **`Free >= ticket - S`** before reusing a receive slot. It queries the destination only if its cached value is too low.

The coordinator keeps releasing completed windows while waiting for the next one.

## Run the example

[Build from source](build.md), then run the following commands in `python/tla_dist_dsl`.

### Generate IR offline

This command prints the frontend IR for eight ranks on one node using MXFP8 and UDMA, without launching the kernel on an NPU. The script uses `--rank-size` only for offline IR generation. For device runs, `torchrun` supplies the total rank count.

```bash
python examples/fusion_ops/alltoall_matmul.py --dump-tlair \
    --rank-size 8 --group-size 8 --format mxfp8 --k 1024
```

### Verify on NPUs

Both configurations use UDMA and require SHMEM with relay disabled. Each node runs eight processes, one per NPU. By default, each rank runs the kernel once and checks the BF16 output and the final values of `Frontier` and `Free`. Check that every rank prints `passed=True`.

Both `torchrun` commands explicitly select BF16. To test MXFP8, replace `--format bf16` with `--format mxfp8 --k 1024`. The script defaults to MXFP8 and `K = 256`, but MXFP8 requires a multiple of `64 × P`, which rules out the default K for both 8 and 16 ranks.

#### Eight devices on one node

`--group-size 8` puts all eight ranks in one group for UDMA transfers.

```bash
torchrun --standalone --nproc-per-node=8 \
    -- examples/fusion_ops/alltoall_matmul.py --format bf16 --group-size 8
```

#### Sixteen devices on two nodes

Each node uses UDMA locally and RDMA between nodes. Run `shmem-config --diagnose` on each node to verify that SHMEM selected an RDMA backend. The DSL reads this setting at runtime. Set `--group-size` to the number of ranks per node.

Set `MASTER_ADDR` to the reachable IP of node 0 on both nodes. Set `NODE_RANK` to 0 on the first node and 1 on the second. Make sure ports 29500 (torchrun) and 8788 (SHMEM) are available on node 0 and reachable from node 1. Run this command on both nodes.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK}" \
    --master-addr="${MASTER_ADDR}" --master-port=29500 \
    -- examples/fusion_ops/alltoall_matmul.py \
    --format bf16 --group-size 8 --shmem-port 8788
```

## Effective bandwidth

Append `--benchmark` to either `torchrun` command. The defaults are 5 warmup iterations and 50 timed iterations. Adjust them with `--warmup` and `--iterations`. Only the last timed iteration is checked. Rank 0 reports results after all ranks pass.

NPU events measure the fused kernel on one stream. For each iteration the script takes the maximum duration across ranks. Their mean, `fused_mean_us`, excludes compilation, warmup, synchronization before launch, and CPU verification.

For each iteration, `peer_bytes` counts the payload sent by one source rank to one remote destination rank, including the shard of A and any scales.

| Input | `peer_bytes` (bytes) | Payload |
| --- | --- | --- |
| BF16 | `M × L × 2` | Two bytes per element |
| MXFP8 | `M × (L + L / 32)` | One byte per element plus one scale byte per 32 elements |

Each rank sends one shard to each of the other `P - 1` ranks. The per-rank total excludes the local shard, incoming data, and synchronization signals.

```text
remote_bytes_per_rank   = peer_bytes × (P - 1)
effective_GBps_per_rank = remote_bytes_per_rank / (fused_mean_us × 1000)
```

The rate is in decimal GB/s per rank. It measures the fused operation, including matrix multiplication, so it is not directly comparable to the link bandwidth of a standalone AllToAll.
