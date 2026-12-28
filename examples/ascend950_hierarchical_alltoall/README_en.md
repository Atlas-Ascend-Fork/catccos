# Ascend 950 Hierarchical AllToAll

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank splits its data and corresponding scales into equal-sized blocks by destination. Source i writes block j directly to receive slot i on destination j, so `output_j[i] = input_i[j]`. Scales follow the same exchange. This sample checks the transferred bytes without performing quantization or matrix multiplication.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Transfers use MTE on the local NPU, UDMA between NPUs on the same host and RDMA between hosts. The compile-time `GROUP_SIZE` determines which ranks belong to each group. Group boundaries must match the physical host boundaries. |

## Sample parameters

`RankSize` is the total number of NPUs. `m` and `n` are the rows and columns sent to one destination. The table lists logical shapes per rank, excluding padding at the end of each slot.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `input` | Input | `[RankSize, m, n]` | FP8 E4M3 | Row-major matrix in destination rank order. |
| `inputScale` | Input | `[RankSize, m, n/32]` | FP8 E8M0 | One scale per 32 values in each row. |
| `output` | Output | `[RankSize, m, n]` | FP8 E4M3 | Ordered by source rank. |
| `outputScale` | Output | `[RankSize, m, n/32]` | FP8 E8M0 | Same source order as the received data. |

## Constraints

- `m` and `n` must be positive integers, with `n` divisible by 32. Each destination receives `m × n + m × (n/32)` valid bytes. Align the two tensors separately to 32 bytes.
- Use 1 to 16 NPUs per host with consecutive local IDs starting at 0, up to 32 NPUs in total. Use the same number of NPUs on each host and set `GROUP_SIZE` to that number at both build time and runtime.
- Use 1, 2 or 4 queue pairs (`QP_NUM`) per peer with the same setting on every node. Every configured queue for each peer in the same group needs a working UDMA route.

## Build, run and verify

### 1. Build the sample

Use the same CANN, SHMEM, network backend and test case file on both hosts. A CPU build of PyTorch with `torch.float8_e4m3fn` support is sufficient for data generation. Run the commands from the CATCCOS repository root.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd examples/ascend950_hierarchical_alltoall

# HNS_1825 example. Choose 0 or 1 to match the SHMEM SDK and NIC firmware.
export SHMEM_RDMA_BACKEND=HNS_1825
export SHMEM_HNS_1825_PI_ON_CHIP=1
GROUP_SIZE=16 bash scripts/build.sh
```

- By default, [build.sh](scripts/build.sh) passes `-soc_type Ascend950` to SHMEM and enables RDMA and multiple links. On XSCALE, set `SHMEM_RDMA_BACKEND=XSCALE` and run `unset SHMEM_HNS_1825_PI_ON_CHIP`.
- [setup.sh](../utils/setup.sh) reuses an existing installation directory. Check `version.info`, the source commit, firmware and backend before switching SDKs. The run script compares the current SDK with the version snapshot saved at build time.
- Configure the devices and NICs on both hosts. When using automatic topology detection on HNS_1825, check the driver's UDMA information and the RoCE addresses in `/var/run/ascend-topologyd/virtualTopology.xml`. See the [SHMEM RDMA sample](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/examples/rdma_demo/README_en.md).

### 2. Run on one host

```bash
NODE_RANK=0 NODE_COUNT=1 GROUP_SIZE=16 IPPORT='tcp://127.0.0.1:8788' \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

For two NPUs, rebuild with `GROUP_SIZE=2 bash scripts/build.sh` and then run `GROUP_SIZE=2 bash scripts/run.sh 0,1`.

### 3. Run on 32 NPUs across two hosts

Use 16 NPUs per host. Set `RANK0_IP` to a reachable address for node 0 and make sure the port is free. Apply the same shared settings in the sample directory on both hosts.

```bash
export NODE_COUNT=2 GROUP_SIZE=16 QP_NUM=1
export IPPORT="tcp://${RANK0_IP:?Set the IP address of node 0}:8788"
export DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

```bash
# Node 0, ranks 0–15
NODE_RANK=0 bash scripts/run.sh "$DEVICES"
```

```bash
# Node 1, ranks 16–31
NODE_RANK=1 bash scripts/run.sh "$DEVICES"
```

Each rank should report `mte=1 udma=15 rdma=16`. To test multiple queue pairs, set `QP_NUM` to 2 or 4 on both hosts and rerun their launch commands. Each peer still uses one AIV.

### 4. Check the results

[run.sh](scripts/run.sh) reads the `m,n` columns of [test_shapes.csv](scripts/test_shapes.csv). The default cases cover 64, 257 and 1024 rows. Set `CSV_FILE` to choose a file and `PYTHON` to select an interpreter.

- [gen_data.py](scripts/gen_data.py) generates inputs and references from source and destination rank IDs. Each host only needs to generate its local data.
- [verify_result.py](scripts/verify_result.py) compares data, scales and alignment padding byte for byte. Each rank log should show `PASS rank=N`. Every case on both hosts should print `[PASS]` and the script should exit with status 0.
- Logs default to `scripts/logs/<timestamp>-node<node_id>-qp<queue_count>/world<rank_count>_m<m>_n<n>/`. Each `rank<N>.log` records one rank's results. The `data/` directory holds inputs, references and outputs. Set `LOG_DIR` to change the log root. If initialization fails, set `SHMEM_LOG_LEVEL=INFO` on both hosts and look for the earliest error.

For rank `<r>`, inspect `rank_<r>_a.bin` and `rank_<r>_a_scale.bin` for the send buffers. Compare `output_<r>.bin` and `output_scale_<r>.bin` with `golden_<r>.bin` and `golden_scale_<r>.bin`, respectively. Each file stores slots in ascending peer order, including alignment padding.

If the log reports `invalid ip_port`, check the complete `tcp://IP:port` value on both hosts. For connection failures, confirm that rank 0 is listening and both hosts can reach the same address. For `aclshmemx_init_attr failed`, start with the earliest SHMEM error in the rank log and check the topology XML, driver and loaded SDK.

## Implementation details

| Component | Role in this sample |
| --- | --- |
| [Hierarchical scheduling](../../docs/en/api/comm/block/comm_block_hierarchical_swizzle.md) | Each AIV handles one destination, up to 32 destinations. MTE processes 64 rows per block and clips the final block to the remaining rows. The network path schedules one logical block each for data and scales. |
| [Block transfers](../../docs/en/api/comm/block/comm_block_hierarchical_copy.md) | MTE transfers one tile at a time. The network path divides contiguous segments among queues. When rows have padding, it transfers the valid columns one row at a time. |
| [Completion signals](../../docs/en/api/comm/tile/tile_hierarchical_ready.md) | The same AIV publishes a flag after transferring both data and scales. AIV 0 calls `WaitAll` to wait for every source. AIC 0 calls `WaitReady` to wait for the local aggregate signal. |
| [Synchronization across all ranks](../../docs/en/design/synchronization.md) | Hierarchical barriers ensure that resources are available when inputs become ready and when output completes. |

When reusing a notification region, increase the nonzero `epoch` on every send. Retain the received data until consumers finish. Reusing receive slots in a loop also requires a release signal from the consumer.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_hierarchical_alltoall.hpp` template](../../docs/en/api/comm/kernel/ascend950_hierarchical_alltoall.md) · [`ascend950_hierarchical_barrier.hpp` template](../../docs/en/api/comm/kernel/ascend950_hierarchical_barrier.md)
