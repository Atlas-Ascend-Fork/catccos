# Ascend 950 QuantMatmul + AllToAll

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank multiplies its local matrices and splits the product evenly along N. Destination j receives column block j from each source i and concatenates these blocks by row in source rank order to form Y. With `w = N/RankSize` and local product `C_i = A_i @ B`, the output satisfies `Y_j[i*M:(i+1)*M, :] = C_i[:, j*w:(j+1)*w]`. MX inputs use scales for dequantization before multiply-accumulation. BF16 inputs multiply directly.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | The AIC writes local results directly to Y. Transfers use UDMA PUT within a host and RDMA PUT (RoCE) between hosts. The compile-time `CATCCOS_HIERARCHICAL_GROUP_SIZE` determines the groups and must match the actual topology. |

## Sample parameters

`RankSize` is the total number of participating NPUs, with one rank per NPU. `M` is the local row count of A, `K` is the shared dimension and `N` is the column count of B. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | MXFP8 E4M3 / MXFP4 E2M1 / BF16 | A distinct row shard on each rank. |
| `B` | Input | `[K, N]` | Same as A | Weights shared across ranks. |
| `aScale` | Input | `[M, K/32]` | FP8 E8M0 | MX inputs only. Groups of 32 values along K in each row. |
| `bScale` | Input | `[K/32, N]` | FP8 E8M0 | MX inputs only. Groups of 32 values along K in each column. |
| `Y` | Output | `[RankSize × M, N/RankSize]` | BF16 | Source i writes the M rows of block i. |

A, B and Y use row-major storage. Pad the number of MX scale groups to an even value. Store `aScale` as `[M, ceil(K/64), 2]` and `bScale` as `[ceil(K/64), N, 2]`. MXFP4 packs two values per byte.

## Constraints

- Use `RankSize` from 2 to 32 across at most two hosts. `rpn` must be between 1 and 16 and match the build-time group size, which defaults to 16. For multiple hosts, select consecutive device IDs starting at 0 on each node.
- The host requires `1 ≤ AIC count ≤ 64` and `2 × AIC count ≥ RankSize` to assign one AIV per destination.
- `M`, `K` and `N` must be positive integers. `K` must be a multiple of 32 and `N` divisible by `RankSize`. MX requires `w` to be a multiple of 256. BF16 requires `w` to be a multiple of 128.
- Each peer uses `lanes` data queue pairs (QPs), ranging from 1 to 4. A round covers `H = M0 × QMMA_OPT_COMM_INTERVAL` rows, up to 8192. The per-queue window of `ceil(H/lanes) × w × 2` bytes must not exceed 256 MiB.

## Two-rank example and pipeline

On two NPUs with MXFP8, `M = 769`, `K = 256` and `N = 1024`, rank 0 takes the left 512 columns from each source and rank 1 takes the right 512. Both get Y of shape `[1538, 512]`. Setting `QMMA_OPT_COMM_INTERVAL=2` with `M0 = 128` gives up to 256 rows per round. Each of the first three rounds processes 256 rows. The last round handles only row 768. Send slots alternate in the order 0, 1, 0, 1.

![QuantMatmul and AllToAll data flow by round on two NPUs](../../docs/en/images/quant_matmul_alltoall.svg)

1. **Compute.** The AIC processes destinations on other hosts first, then peers on the same host and finally the local NPU. It writes remote column blocks to `TX[round % 2][peer]` and local blocks directly to Y without storing the full C. Each AIC publishes a completion flag per destination. Each flag occupies a dedicated 64 bytes and includes the epoch and absolute round number.
2. **Send.** `HierarchicalCommSwizzle` assigns one AIV per destination. Each AIV waits only for its destination's AIC flags, then calls `CommBlock` to send the full window. The remote offset in Y depends on the source and absolute row number.
3. **Reuse.** The kernel allocates only `min(2, ceil(M/H))` send slots. Before reuse, the AIV waits for UDMA completion on each queue. `CommBlock` waits for RDMA completion. All local AIVs synchronize, including idle AIVs and the one assigned to the local destination, then signal the AIC through `slotReleased`. Only then can the old slot be overwritten.
4. **Finish.** `TileHierarchicalReady::Notify` confirms the remaining sends have completed and reuses QP0 to signal peers. AIV 0 calls `WaitAll` to wait for every source. The host runs `HierarchicalBarrier` before and after the fused kernel. Slot rotation requires only local synchronization.

The [device configuration](ascend950_quant_matmul_alltoall_device.h) selects matrix multiplication and communication templates. The [host entry point](main.cpp) handles tiling, resource checks and launch. Communication timing covers AIV submission, per-destination waits and queue waits before reclamation.

## Build, run and verify

### 1. Build the project

Load CANN and Python, then enter the sample directory from the repository root. Choose one of the three build commands according to the hardware and group size. Even a single-host run needs an SHMEM SDK that matches the selected backend. The script checks the backend, SoC and submodule version in `version.info`.

```bash
cd examples/ascend950_quant_matmul_alltoall

# HNS_1825 host
SHMEM_RDMA_BACKEND=HNS_1825 bash scripts/build.sh

# XSCALE host
SHMEM_RDMA_BACKEND=XSCALE bash scripts/build.sh

# For 8 NPUs per host on two hosts, set both group size and QMMA_RPN to 8
SHMEM_RDMA_BACKEND=HNS_1825 bash scripts/build.sh \
  -DCATCCOS_HIERARCHICAL_GROUP_SIZE=8
```

- Set `QMMA_BUILD_DIR` to use a different build directory. The default is `build/ascend950_quant_matmul_alltoall/`.
- The executable is `build/ascend950_quant_matmul_alltoall/bin/ascend950_quant_matmul_alltoall`.

### 2. Run on a single host

```bash
# MXFP8 on two NPUs with default shapes from scripts/test_shapes.csv
bash scripts/run.sh 0,1

# The two-rank example above processes 256, 256, 256 and 1 rows in four rounds
QMMA_M=769 QMMA_K=256 QMMA_N=1024 QMMA_OPT_COMM_INTERVAL=2 \
  bash scripts/run.sh local 0,1 0

# Select fmt=2 (BF16), one shape and a communication interval
QMMA_M=256 QMMA_K=64 QMMA_N=1024 QMMA_OPT_COMM_INTERVAL=3 \
  bash scripts/run.sh local 0,1 2
```

`run.sh` generates inputs and references from the `M,K,N` columns of [test_shapes.csv](scripts/test_shapes.csv), launches all ranks and checks them individually. Every executed case should show `precision PASS` and `[PASS]`. Check `skipped` in the summary for incompatible CSV rows. With `QMMA_SKIP_VERIFY=1`, the script only runs the operator. `[SKIP VERIFY]` means it skipped the accuracy check. Logs default to `QMMA_DATA_DIR/logs/<run>/shape.../rank<N>.log`.

**Parameters**

```text
run.sh [local] <device_list> [fmt] [slots] [lanes] [rpn] [world_size] [rank_start] [ip_port]
run.sh cross <node_id> <node0_ip> [local_device_start]
```

| Parameter | Description | Default |
| :-- | :-- | :-- |
| `device_list` | Comma-separated list of participating local NPU IDs | Required |
| `fmt` | `0`=MXFP8, `1`=MXFP4, `2`=BF16 | 0 |
| `slots` | Legacy argument accepted for compatibility and ignored | 2 |
| `lanes` | Data QPs per peer, in `1..4`. Completion signals reuse QP0 | 1 |
| `rpn` | Ranks per node in node-major order. Must match the build-time group size | Build-time value (default 16) |
| `world_size` | Total ranks, at least 2 | Device count |
| `rank_start` | First rank ID on this node | 0 |
| `ip_port` | SHMEM initialization address. For multiple hosts, use a reachable address for node 0 | `tcp://127.0.0.1:8788` |

### 3. Environment variables

| Environment variable | Description | Default |
| :-- | :-- | :-- |
| `QMMA_OPT_COMM_INTERVAL` | Rows per round equal `M0 × interval`. BF16 N128 uses `M0=256` and intervals in `1..32`. Other configurations use `M0=128` and intervals in `1..64` | `clamp(⌈M/256⌉, 1, 32)` |
| `QMMA_M` / `QMMA_K` / `QMMA_N` | Three dimensions of a single shape | Read from CSV |
| `QMMA_TEST_SHAPES` | Custom shape CSV path | `scripts/test_shapes.csv` |
| `QMMA_BUILD_DIR` | Build directory | `build/ascend950_quant_matmul_alltoall` |
| `QMMA_DATA_DIR` | Root directory for data, cache and logs | `out/qmma/functional` |
| `QMMA_LOG_DIR` | Root directory for rank logs | `QMMA_DATA_DIR/logs` |
| `QMMA_SHMEM_HEAP_MB` | Symmetric heap size in MiB. Must be even. Calculated automatically by shape when unset | Automatic |

### 4. Run across hosts

Use the same build, matrix shapes, format, queue count and communication interval on both hosts. Set `NODE0_IP` to a reachable address for node 0 on both hosts.
This example uses 16 NPUs per host. Replace `192.0.2.1` with the actual IP address of node 0 on both hosts and run the commands for the corresponding node.

```bash
# Node 0 (16 NPUs)
export NODE0_IP=192.0.2.1
QMMA_RPN=16 QMMA_WORLD_SIZE=32 QMMA_LANES=2 QMMA_M=256 QMMA_N=8192 QMMA_K=64 \
  bash scripts/run.sh cross 0 "$NODE0_IP"

# Node 1
export NODE0_IP=192.0.2.1
QMMA_RPN=16 QMMA_WORLD_SIZE=32 QMMA_LANES=2 QMMA_M=256 QMMA_N=8192 QMMA_K=64 \
  bash scripts/run.sh cross 1 "$NODE0_IP"
```

- In `run.sh cross <node_id> <node0_ip> [local_device_start]`, `node_id` is 0 or 1. The only supported `local_device_start` is 0.
- `QMMA_RPN` is the number of ranks per node and must equal `CATCCOS_HIERARCHICAL_GROUP_SIZE`. `QMMA_WORLD_SIZE`
  is the total number of ranks. `QMMA_LANES` sets the data QP count. `QMMA_FMT` selects the format and defaults to 0.
- Results go to `out/qmma/cross_node_P<RankSize>/node<node_id>/`.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_quant_matmul_alltoall.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) · [`ascend950_hierarchical_barrier.hpp` template](../../docs/en/api/comm/kernel/ascend950_hierarchical_barrier.md) · [Two-rank pipeline diagram](../../docs/en/design/pipeline.md)
