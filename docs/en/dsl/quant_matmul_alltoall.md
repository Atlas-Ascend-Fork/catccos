# QuantMatmul-AllToAll

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [Source](../../../python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py) · [简体中文](../../zh/dsl/quant_matmul_alltoall.md)

Each rank computes `A @ B` and splits the result along N by destination. With P ranks, each destination stacks P BF16 shards of shape `M × (N/P)` in source-rank order, producing a tensor of shape `(P × M, N/P)`. Quantization scales stay local.

For two devices, A₀ and A₁ are the local inputs. B₀ and B₁ are the left and right halves of the same weight matrix.

| Output rows | Output on rank 0 | Output on rank 1 |
| --- | --- | --- |
| `[0, M)` | A₀ × B₀, local write | A₀ × B₁, from rank 0 |
| `[M, 2M)` | A₁ × B₀, from rank 1 | A₁ × B₁, local write |

## Requirements

After [building the DSL](build.md), run the commands below from `python/tla_dist_dsl`. Assign one visible device per process. For multiple nodes, use equal process counts and consecutive global ranks on each node.

| Argument | Meaning |
| --- | --- |
| `--format` | Defaults to `mxfp8` (E4M3). Also accepts `mxfp4` (E2M1) and `bf16`. |
| `--m`, `--n`, `--k` | Positive dimensions. P ranges from 2 to 32. N must be divisible by `128 × P` and K by 128. M can have a tail. |
| `--group-size` | Omit or set to 0 for single-node MTE. A positive value must match the process count per node. Multi-node launches default to `LOCAL_WORLD_SIZE`. |
| `--comm-interval` | Maximum number of 128-row tiles per round. The default adapts to M. Explicit values range from 1 to 64. |
| `--shmem-port` | Defaults to 8788 on two nodes. Choose a free, reachable port distinct from `MASTER_PORT`. |

## Verify on two local devices

Use `--dump-tlair` to inspect the IR. Only offline IR generation uses `--rank-size`. Torchrun supplies the rank count during device execution.

```bash
python examples/fusion_ops/quant_matmul_alltoall.py --dump-tlair --rank-size 2
```

Run the following commands to test MTE and UDMA in turn. Single-node runs initialize SHMEM with a UID unless `--shmem-port` selects DEFAULT mode. Keep `--` after the script name to separate example arguments from torchrun arguments.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 --force-recompile

python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 --group-size 2
```

With the defaults `M=385`, `N=1024` and `K=256`, each rank produces an output of shape `(770, 512)`.

## Verify on two nodes with 32 devices

Use 16 devices per node. Transfers to peers on the same node use UDMA and transfers to other nodes use RDMA. On both nodes, [check the RDMA backend](build.md) selected by SHMEM and keep UDMA relay disabled.

1. Set `MASTER_ADDR` on both nodes to a reachable IP address of node 0. Run `export NODE_RANK=0` on node 0 and `export NODE_RANK=1` on node 1.
2. Define this function in Bash on both nodes and launch with the same arguments. Torchrun uses `MASTER_PORT`. SHMEM connects to `tcp://<MASTER_ADDR>:8788` in [DEFAULT mode](host.md).

```bash
run_qmma_32() {
  python -m torch.distributed.run --nnodes=2 --nproc-per-node=16 \
    --node-rank="${NODE_RANK:?set 0 or 1}" --master-addr="${MASTER_ADDR:?set node 0 IP}" \
    --master-port="${MASTER_PORT:-29500}" \
    examples/fusion_ops/quant_matmul_alltoall.py -- \
    --group-size 16 --shmem-port 8788 --format mxfp8 "$@"
}

run_qmma_32 --m 769 --n 8192 --k 256 --force-recompile
```

**Success criteria** are `output=(24608, 256) passed=True` on all 32 ranks and a zero exit code on both nodes. The example gathers decoded inputs, computes the expected local shards on the CPU, rounds to BF16 and compares with `torch.allclose` using `rtol=1/64` and `atol=1/16`.

## Measure bandwidth

Both examples send 1 MiB of BF16 results per peer. For two nodes, reuse the Bash function above on both nodes.

**Two local devices**

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 \
  --m 512 --n 2048 --k 256 --benchmark --warmup 5 --iterations 50
```

**32 devices on two nodes**

```bash
run_qmma_32 --m 1024 --n 16384 --k 256 --benchmark --warmup 5 --iterations 50
```

Change M and N to select a payload and keep `K=256`. Each shard below spans a multiple of 256 columns, matching the C++ MX configurations. The DSL also supports a 128-column tail per shard.

| Payload per peer | M (2 ranks) | N (2 ranks) | M (32 ranks) | N (32 ranks) |
| --- | ---: | ---: | ---: | ---: |
| 4 KiB | 8 | 512 | 8 | 8192 |
| 64 KiB | 128 | 512 | 128 | 8192 |
| 1 MiB | 512 | 2048 | 1024 | 16384 |
| 4 MiB | 1024 | 4096 | 2048 | 32768 |
| 8 MiB | 2048 | 4096 | 4096 | 32768 |

After all ranks pass verification, rank 0 prints one `benchmark` line. For each timed iteration, the sample takes the maximum NPU event time across ranks. It excludes warmup and reports the mean `fused_mean_us` and the 95th percentile `fused_p95_us`.

Timing includes matrix multiplication, transfers and device-side synchronization. It excludes compilation, the pre-launch rendezvous, the two-node Gloo barrier before readback and CPU verification. Host submission gaps can affect short kernels.

| Field | Formula | 32 ranks, 1 MiB per peer |
| --- | --- | --- |
| `peer_bytes` | `M × (N/P) × 2` | 1,048,576 B |
| `remote_bytes_per_rank` | `peer_bytes × (P - 1)` | 32,505,856 B |
| `effective_GBps_per_rank` | `remote_bytes_per_rank / (fused_mean_us × 1000)` | Total bytes sent to 31 peers by one rank, expressed as a rate in decimal GB/s. |

This measures effective throughput over the entire fused operation. The byte count excludes the local shard and received data.

## Communication rounds and synchronization

The [fused kernel](../../../python/tla_dist_dsl/examples/common/dgemm/kernel/quant_matmul_alltoall.py) writes the local shard directly to the output and remote shards to two alternating TX stages. The layout is `[stage, destination rank, row, shard column]`.

```mermaid
flowchart TD
    A["AIC computes this round's tiles"] --> B["Write local shard to output"]
    A --> C["Write remote shards to TX stage 0 or 1"]
    C --> D["Single-node MTE<br/>Paired AIV copies tiles"]
    C --> E["Hierarchical path<br/>AIV checks the peer count and issues a PUT"]
    D --> F["Release after MTE stores<br/>Finish with barrier_all"]
    E --> G["Before reuse, drain queues<br/>Local AIVs meet and release the stage"]
    G -.-> A
    E --> H["After all rounds<br/>Send Ready and wait for every source"]
```

Each round processes at most `128 × commInterval` rows. The default is `commInterval = min(32, max(1, ceil(M/256)))`. For M = 769, the two-node example handles 512 rows and then 257. With `--comm-interval 2` the rounds cover 256, 256, 256 and 1 row. Round 3 reuses stage 0 for the first time.

**Synchronization on the hierarchical path**

1. **Produce data.** Before reusing a TX stage, each AIC waits for its release. After FIX writes its last tile for a peer in the current round, the AIC increments the local counter for that stage and peer.
2. **Send by peer.** Peers in other groups are scheduled first. One AIV owns QP0 for each peer. It can submit a PUT for the contiguous window as soon as all contributing AICs have finished that peer, independently of other peers. Large windows split at the [request limits](rma.md).
3. **Release a stage.** Before reuse, each AIV calls `quiet` for its peers. Local AIVs meet at `all_sent` before signaling that AICs can overwrite the stage.
4. **Confirm receipt.** After all rounds, RDMA posts Ready after data on the same ordered QP0. UDMA calls `quiet` for outstanding data before sending Ready. Both paths wait for the Ready PUT to complete. Local AIV 0 waits until every remote source's flag reaches the launch `epoch`. See [notify_peer and wait_all](../../../python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py).

## Compute tiles

The example shares [TilingParams](../../../python/tla_dist_dsl/examples/common/params.py) with Matmul-ReduceScatter. It sets `use_mx` and `group_size` to select the compute and communication paths. Each L1 K tile supplies successive L0 K slices and their MX scales when applicable. Only the first K slice initializes the accumulator for an output tile.

| Input | L1 tile (M × N × K) | L0 tile (M × N × K) |
| --- | --- | --- |
| MXFP8 | 128 × 256 × 256 | 128 × 256 × 128 |
| MXFP4 | 128 × 256 × 512 | 128 × 256 × 128 |
| BF16 | 128 × 256 × 256 | 128 × 256 × 64 |
