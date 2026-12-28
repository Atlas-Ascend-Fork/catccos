# Ascend 950 AllToAll + MatMul (windowed fusion)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank holds a shard of A along K and splits it into RankSize row blocks by destination. Destination j takes block j from each source, concatenates the blocks along K and multiplies the result by its local B. The kernel overlaps AllToAll and matrix multiplication in windows of rows, accumulates in FP32 and converts the result to BF16.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | The AIC reads local data directly. Transfers use UDMA PUT within a host and RDMA PUT between hosts. The MXFP8 path also exchanges scales for A. |

## Sample parameters

`RankSize` is the total number of NPUs, `M` is the number of output rows per NPU and `localK = K/RankSize`. The table lists logical shapes per rank. MXFP8 multiply-accumulate operations apply the corresponding scales to the inputs.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[RankSize × M, localK]` | MXFP8 E4M3 / BF16 | Row-major, grouped contiguously by destination rank. |
| `B` | Input | `[K, N]` | Same as A | Column-major, with the full K dimension on each rank. |
| `AScale` | Input | `[RankSize × M, localK/32]` | FP8 E8M0 | MXFP8 only. Stored as `[RankSize × M, localK/64, 2]`. |
| `BScale` | Input | `[K/32, N]` | FP8 E8M0 | MXFP8 only. Stored as `[N, K/64, 2]`. |
| `C` | Output | `[M, N]` | BF16 | Row-major result accumulated across the K shards from all sources. |

In `test_shapes.csv`, `M,K,N` mean the per-rank pre-communication row count, the full reduction dimension `K` and the output width. Each rank holds `localK = K/RankSize` columns before communication, and each rank produces an output of `[M,N]`.

## Constraints

- Use one or two hosts, with up to 16 NPUs per host. The test script supports 2, 4, 8, 16 or 32 NPUs in total. Both hosts must use the same number of NPUs. Set `GROUP_SIZE` at build time and `LOCAL_RANKS` at runtime to the number of participating NPUs per host.
- `M`, `N` and `K` must be positive integers. `N` must be a multiple of 16 and `K` must be divisible by `RankSize`. MXFP8 requires `localK` to be a multiple of 64.
- `WINDOW_ROWS` must be a positive multiple of 256 and `RING_SLOTS` must be at least 2. The script checks that the NPUs are idle before launch. The AIV count and `2 × AIC count` must each be at least `RankSize + 1`.

## Build, run and verify

Load the local CANN environment and enter the sample directory from the repository root. Data generation and verification require Python 3.10+ and NumPy.

```bash
source /path/to/cann/set_env.sh
cd examples/ascend950_alltoall_matmul_fused
```

### Eight NPUs on one host (UDMA)

```bash
SHMEM_RDMA_BACKEND=NONE GROUP_SIZE=8 bash scripts/build.sh
export NODE_COUNT=1 LOCAL_RANKS=8
DTYPE=mxfp8 M=10000 N=4096 K=2048 bash scripts/run.sh
DTYPE=bf16  M=3667  N=3328 K=12288 bash scripts/run.sh
```

### 32 NPUs on two hosts (UDMA within each host, RDMA between hosts)

This example uses HNS 1825. Use matching SHMEM SDKs and identical settings on both hosts. Run these build commands on each host.

```bash
export SHMEM_RDMA_BACKEND=HNS_1825
export SHMEM_HNS_1825_PI_ON_CHIP=1  # Select according to firmware. Use 0 for legacy mode.
export IBV_EXTEND_DRIVERS=/path/to/libhrn5-rdmav34.so
GROUP_SIZE=16 bash scripts/build.sh
```

Use the same node 0 address on both hosts. Set the node ID separately on each host and launch the corresponding commands on both.

```bash
export IPPORT=tcp://192.0.2.1:12560  # Replace with a reachable address for node 0
export NODE_RANK=0                   # Set to 1 on node 1
export NODE_COUNT=2 LOCAL_RANKS=16
# Use the same input format on both hosts
DTYPE=mxfp8 M=10000 N=4096 K=8192 bash scripts/run.sh
# Or
DTYPE=bf16  M=3667  N=3328 K=12288 bash scripts/run.sh
```

With the default `CHECK_RESULT=1`, the script generates inputs and compares results element by element. Each node should report `[PASS]`. See `LOG_DIR/correctness.log` for details. With `CHECK_RESULT=0`, `[PASS]` confirms only that execution succeeded.

## Command line and kernel template arguments

`run.sh` starts one process per NPU and invokes the executable under `build/bin/` in the repository with the arguments in the order shown below. The `DTYPE` environment variable selects the input format and defaults to `mxfp8`.

```text
a2a_matmul rank_size rank_id ip_port M N K [data_path] [device_id_list]
```

| Parameter | Meaning |
| --- | --- |
| `rank_size`, `rank_id` | Total number of NPUs and this process's zero-based global rank. The script assigns ranks as `NODE_RANK × LOCAL_RANKS + local device index`. |
| `ip_port` | Shared address of node 0 in `tcp://host:port` format. |
| `M`, `N`, `K` | `M` gives the number of output rows per NPU. `N` gives the number of output columns and must be a positive multiple of 16. `K` is the full reduction dimension after AllToAll. Each rank's `localK = K / rank_size` must be a positive integer. |
| `data_path`, `device_id_list` | Optional input/output directory and list of local physical device IDs such as `0,1,2,3`. Leave `DATA_PATH` empty for the script to generate data. |

MXFP8 selects a K tile of 256, 128 or 64 based on `localK`. It loads scales for A and B together for the largest group of 1 to 4 tiles that evenly divides `localK / TileK`. Each group stays within one source's K shard, so `localK` need not be a multiple of 1024. For example, `localK=512/768/1536` uses groups of 2/3/3 tiles, respectively. A shard of 1536 takes two groups and 2304 takes three. The fallback is one tile and the upper limit is four. For the largest current tile, the A, B and scale buffers total 432 KiB. A separate compile-time check verifies actual L1 usage.

For both formats, pass `problemShape = {rank_size × M, N, localK}` to the C++ kernel first, followed by the local rank, total rank count and window height. Then pass `ptrA, ptrB, ptrC` for BF16 or `ptrA, ptrB, ptrScaleA, ptrScaleB, ptrC` for MXFP8. Finish with the SHMEM symmetric base address, the last ticket from the previous round and the slot count, in that order.

Set `M`, `N` and `K` for a single shape. To run the repository's batch cases, configure the launch environment above for the desired rank count and run `DTYPE=mxfp8 CSV_FILE=scripts/test_shapes.csv bash scripts/run.sh` or set `DTYPE` to `bf16`. The CSV column order is `DTYPE,M,K,N`. Small MXFP8 cases exercise different K tiles, scale groups and tail blocks.

## SHMEM and window synchronization

Each NPU defaults to four slots (`RING_SLOTS=4`) and 512 rows per window (`WINDOW_ROWS=512`). Windows receive increasing `ticket` numbers starting at 1. Each receiving rank tracks progress in its own SHMEM.

1. **Data arrival.** The sending AIV writes A for this window, plus AScale for MXFP8, to the remote receive slot and writes the ticket to the remote `ready[source rank]`. UDMA waits for the data write to finish before signaling. RDMA submits the data and signal in order on the same queue. The AIC reads its local shard directly from ordinary GM.
2. **Computation.** For both formats, each AIC computes the local K segment first, then visits the other sources in rank order. Before reading a remote source for the first time, it calls the shared `WaitSource(source, ticket)`. Computation can start as soon as that source's A and optional AScale arrive. The input view caches the ready sources. All segments accumulate in FP32 and the result converts to BF16 once at the end. The coordinating AIV advances the local `frontier` only when all other ranks' `ready` values reach the current ticket. This bounds receive slot release. The shared `WaitReady` and `WaitAll` semantics remain unchanged, so other operators can still wait for a full window.
3. **Receive slot release.** Each AIC writes `done[core ID]` after reading this window's inputs. Multiply-accumulate operations and C writes may continue. An AIC with no assigned tiles can write `done` immediately. The coordinating AIV advances the local `free` counter at the pace of the slowest AIC, capped by the `frontier` reached by all sources. With four slots, for example, the sender must confirm `free >= 1` on the destination before window 5 can overwrite window 1.

RDMA also stages sends in local SHMEM. Before reusing a send slot, confirm that the previous RDMA request on that slot has completed. For consecutive calls, ranks synchronize at a barrier between rounds. Tickets keep increasing when the layout stays the same. Set `RING_SLOTS` to at least 2. The user heap is allocated according to the layout. Window height must be a positive multiple of 256.

The host reads the AIC count from the current device. The kernel schedules regular and final windows using the actual number of launched cores. For the final window, it considers permitted splits of M in units of 16 rows. It estimates each core's load from its cumulative aligned row count across earlier windows and the final one, then minimizes the peak. The same comparison applies when the last window has a multiple of 256 rows, including a full communication window. The regular tiling is always a candidate and wins ties. All alternative splits and assignments must keep the busiest core's cumulative MatMul count at or below the regular tiling's count. This also applies when only core assignments change. If N has a partial tile, the kernel keeps the regular tiling. The policy works independently of any fixed device model, core count or shape.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_alltoall_matmul_fused.hpp` template](../../docs/en/api/dgemm/kernel/ascend950_alltoall_matmul_fused.md) · [`ascend950_hierarchical_barrier.hpp` template](../../docs/en/api/comm/kernel/ascend950_hierarchical_barrier.md)
