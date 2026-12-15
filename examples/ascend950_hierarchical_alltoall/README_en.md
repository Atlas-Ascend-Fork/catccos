# `ascend950_hierarchical_alltoall` Sample

`input[p]` of source rank `r` is Put into `output[r]` of rank `p`. The data of each peer is an equal-size
`Element` RowMajor matrix, and the corresponding `ElementScale` scale matrix is transferred. The same kernel is used for single-machine and cross-machine scenarios: self goes through MTE, the same machine goes through UDMA, and across machines goes through RDMA.

`main.cpp` uniformly sets `Element = float8_e4m3_t` and `ElementScale = float8_e8m0_t`,
and both the Host operator and the Device Config receive these two type template parameters. The data shape of each peer is `m × n`,
requiring `m/n` to be positive and `n` to be divisible by 32; scales are organized in groups of 32 elements per row, with shape `m × (n/32)`.
For the default types, the valid communication bytes per peer are `m*n + m*(n/32)`, and the two tensors use aligned slots respectively.
The `Params` of the kernel computes the scale column count and the two peer strides according to `m/n` and the element types, so the entry does not need to pass these derived parameters.
This sample only verifies the as-is transfer of data and scales, and does not perform quantization or matrix multiplication.

## Code Structure

It follows the Options → Config/DeviceOp → Host operator structure of `ascend950_mxfp8_matmul_alltoall`:

| Layer | File | Responsibility |
|---|---|---|
| Entry | `main.cpp` | Parameters, fixed tiling, DeviceOp assembly, and a single function test |
| Host | `ascend950_hierarchical_alltoall_host.h` | ACL/SHMEM lifecycle, layouts, allocation, binary read/write, and routing checks |
| Config | `ascend950_hierarchical_alltoall_device.h` | Assembles the Scheduler, Tile, Block, Kernel, and Device types |
| Scheduler | `include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp` | Peers, transports, communication rounds, and tail rounds |
| Block | `include/catccos/comm/block/comm_block_hierarchical_copy.hpp` | Link selection, UB stages, MTE TileSwizzle blocking, network QP sharding, and submission |
| Tile | `include/catccos/comm/tile/tile_remote_copy.hpp` | Reuses the original MTE specialization to perform GM → UB → GM transfers |
| Ready | `include/catccos/comm/tile/tile_hierarchical_ready.hpp` | Completion waiting, per-source notification, and reception-ready aggregation |
| Kernel | `include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp` | Address slicing, commIdx loops, and the reception-ready protocol |
| Barrier | `include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp` | CATCCOS hierarchical synchronization, with UDMA within a group and RDMA across groups |

The Host operator inherits `CatccosOperator` and implements the allocation, result writing, parameter check, workspace, and kernel type interfaces.
`CocTilingParams.m/n` represents the numbers of rows and columns of each peer's matrix, and `COMM_BLOCK_M` represents the number of rows transferred per MTE round, which is fixed to 64 in the Device Config and passed in as a Swizzle template parameter;
pure communication parameters are checked through `CheckCocTilingParams`, without using the base class's common GEMM parameter checks.
`KernelParams.ptrA/ptrC` point to the data input and output respectively, and `customPtrs[0/1]` point to the scale input and output.
All four tensors are memory views within the same SHMEM allocation held by the Host operator,
released uniformly by its destructor, without calling `FreeDeviceSpace` which uses `aclrtFree`.
`scripts/gen_data.py` uses PyTorch on the CPU to generate E4M3 data and E8M0 scale bit encodings;
the Host reads the binary inputs with typed buffers, writes out the results after execution, and `scripts/verify_result.py` verifies against the golden files byte by byte.
The kernel receives the Scheduler through templates, and the concrete layering policy is selected by the Config.
The Config passes `TileRemoteCopy<..., CopyDirect::Put, CopyTransport::Mte>` for data and scale respectively,
and passes CATLASS's `EpilogueIdentityTileSwizzle` as the TileSwizzle of MTE;
the hierarchical communication logic is placed uniformly in `comm_block_hierarchical_copy.hpp`, without wrapping an extra hierarchical Copy Tile.

## Communication Constraints

- `CORE_COUNT=32` is the AIV/peer upper limit supported by the policy, not the total core count of the chip read automatically.
  One AIV corresponds to one peer and is responsible for all QPs of that peer; adding QPs does not increase the number of AIVs. The blockDim of MIX 1:2 is obtained through the platform interface `GetCoreNumAic()`,
  and AIVs beyond the number of peers exit directly. After AIV 0 finishes sending, it also acts as the reception coordinator of this card; AIC 0 performs the ready wait verification, and other AICs stay idle.
- The Swizzle uses `HierarchicalCommSwizzle<CORE_COUNT, GROUP_SIZE, COMM_BLOCK_M>`; both the group size and the number of rows of the MTE communication block are compile-time parameters, and the example defaults to `GROUP_SIZE=16`.
  The run parameter `group_size` must be consistent with the compiled value and correspond to real servers; the UBX launcher requires it to equal the number of cards participating on this machine.
  A four-card UB direct-connection clique is not the UDMA domain of the whole server; 16 cards on a single machine must use group=16.
- Each MTE `commIdx` corresponds to `COMM_BLOCK_M=64` rows, with truncation in tail rounds, and `coreLoops=ceil(m/64)`.
  UDMA/RDMA schedule only one round for the data and scale of each peer respectively; for non-empty tensors, `coreLoops=1`, sending the whole tensor directly.
  With `QP_NUM=1`, each contiguous tensor submits NBI only once within the single-request limit; multiple QPs split the whole tensor into contiguous, non-overlapping segments,
  with segment boundaries aligned to 32 bytes relative to the whole tensor,
  and the tail of less than 32 bytes belongs to the last QP; small sizes may use only part of the QPs. Segmentation happens again when the 256 MiB single-request limit is exceeded.
  Row-padding layouts are sharded row by row, transferring only valid columns, without overwriting padding.
  MTE splits the block into 2D tiles with `TileSwizzle` inside the Block, preserving the original strides of the source/target, and then calls the original MTE Tile.
  The column count of a tile is at most `32768 / sizeof(Element)`, and the row count is constrained by `tileM * AlignUp(tileN * sizeof(Element), 32) <= 32768`,
  and is truncated to the actual rows and columns of the current block. Data and scale are computed separately, and both contiguous layouts and row-padding layouts share this path.
  For example, an FP8 `64 × 256` block calls one `64 × 256` Tile, and a `64 × 1024` block is split into two `32 × 1024` Tiles.
  The network path is still called directly by the Block through the SHMEM QP interfaces, without going through the MTE TileSwizzle.
- The same AIV first transfers the data of that peer and then the scale; both use the same peer/QP, and sequentially reuse the UB and events.
  The Block of UDMA only submits NBI; RDMA performs per-QP quiet within the Block call of each tensor, and MTE waits for the transfer events in the Block.
  After both data and scale are submitted, the Ready Tile ensures all QPs have completed before sending the ready flag of this batch through QP0 and waiting for the flag to be sent.
  Both network transfers first submit the QP shards of a tensor, and then wait for completion at the positions described above.
- Each peer slot is aligned to 32 bytes; when the tail of the scale slot is less than 32 bytes, it is padded with `0xa5`. Both data and scale verify the valid content and the unwritten padding independently.
- SHMEM configures the number of UDMA/RDMA QPs per peer according to `QP_NUM=1/2/4`, with 1 as the default.
  All configured QPs of every remote peer in the same group must have a UDMA route; a missing route is an error.
  Shared jetty is explicitly disabled, ensuring that different AIVs do not concurrently modify the same shared SQ/CQ.
- Host order: read/upload/clear → input barrier → data kernel (including the reception-ready wait of this card) / stream synchronization → write out results → output-end barrier.
  After all processes of this machine exit, the run script verifies the binary results. No extra completion barrier is called after the data kernel.
  The input and output-end barriers still use CATCCOS's own single-AIV kernel, QP0, and an independent symmetric flag area,
  executed sequentially on the same stream as the data kernel, responsible for the global synchronization before start and resource release.

## Reception Ready and Fusion Integration

`TileHierarchicalReady` uses an independent symmetric workspace, where the ready of each source, the sent value of each destination peer, and
the frontier of this card each occupy an independent cache line. The Host initializes it once with `aclshmem_calloc` and passes it to `DeviceOp.Initialize`.
The current function sample treats the complete peer tensors of data and scale as one batch, with `epoch=1`:

```text
Each sending AIV: data + scale → Notify(peer, transport, epoch, qpNum, scratch, eventId)
AIV 0 of this card: finish its own sending first → WaitAll(epoch) → publish the frontier of this card
AIC 0 of this card: WaitReady(epoch) → return (the function sample does not execute matmul)
```

`Notify` writes `ready[source]` of the receiving card with QP0 after all data QPs of UDMA/RDMA are quiet;
the self path writes the local slot after MTE3 completes. `WaitAll` waits for the value of every source to be no less than the epoch of this batch,
and then publishes the frontier of this card. `WaitReady` can be called by the AIC/AIV of fused operators before reading the data of this batch.
This guarantees that this card has received all sources; **it is not the global barrier of all cards ending this batch at the same time**.

Multi-batch fusion keeps the outer window loop on the caller side: reconstruct the Swizzle according to the actual row count of this batch, update the source/destination offsets of data and scale,
and call `Notify` once after all BlockCopy of that peer completes. Each window uses an increasing non-zero epoch;
the sender of the same peer must submit in epoch order. The coordinator calls `WaitAll(epoch)` in sequence, and consumers call `WaitReady(epoch)` before computing.
You can let AIV 0 send first and then coordinate as in this example, or let the fused kernel allocate an independent coordinating AIV (the actual core count must be sufficient).
The caller provides an exclusive and idle `UB_BYTES=256`-byte UB and event for notification, keeping the single-AIV/QP ownership of each peer.

Reusing the workspace across kernels must also increase `Arguments.epoch`; it must not wrap around, be cleared during a run, or start kernels sharing QPs concurrently.
The received data of each window must be kept until consumption completes; ready does not include a consumption-completion confirmation, and an additional release protocol is needed when using circular buffers.
This example is still a single-batch function test, without multi-batch matmul or performance tests.

## Build

SHMEM is fixed to the `v1.9.0` release node `b15f19c9f3b2a877231cbbc378d529846e178b96`.
SHMEM uses the original code of that node, and CATCCOS does not apply any sub-repository patches.
Upgrading requires rebuilding both SHMEM and the sample at the same time; you cannot keep using the old install by only switching the source code.
`setup.sh` reuses a valid `SHMEM_HOME_PATH` or an existing install, and rerunning the `build.sh` of the sample does not automatically upgrade that SDK.

Under HNS_1825, there is no need to manually provide `/etc/hccl_rootinfo.json`: SHMEM still obtains the UDMA EID/topology from the driver,
and obtains the RoCE NIC IP from `/var/run/ascend-topologyd/virtualTopology.xml`.
v1.8.0 has fixed the acquisition of the server identifier: it prefers the super-pod/server identifier returned by the driver,
and falls back to `/proc/sys/kernel/random/boot_id` when unavailable; when using the fallback path, containers on the same machine must see a consistent host boot ID.
This example directly uses SHMEM's automatic topology generation and no longer overrides `get_server_id` or depends on its private header files.
Existing rootinfo still follows SHMEM's file-first rule.
`GROUP_SIZE` only controls the same-group/cross-group communication selection of this example, and must still be consistent with the actual server boundaries.

The target machine requires Linux, Ascend 950PR&950DT products, matching CANN/Bisheng, and RDMA providers.
For the NIC, driver, and `IBV_EXTEND_DRIVERS` configuration, refer to
[SHMEM RDMA environment requirements](https://gitcode.com/cann/shmem/blob/v1.9.0/examples/rdma_demo/README.md).
The following uses the HNS_1825 backend and is executed in the CATCCOS repository root directory:

```bash
export CANN_PATH=/usr/local/Ascend/ascend-toolkit  # Modify according to the actual installation path
source "${CANN_PATH}/set_env.sh"
export SHMEM_RDMA_BACKEND=HNS_1825
export SHMEM_HNS_1825_PI_ON_CHIP=1  # Consistent with the SDK and the target firmware; set to 0 in legacy mode

cd examples/ascend950_hierarchical_alltoall
GROUP_SIZE=16 SHMEM_BUILD_ARGS="-enable_rdma -rdma_backend HNS_1825 -multi_link" bash scripts/build.sh
```

`-multi_link` is used for multi-level switching network routing across UB cliques. XSCALE machines must switch to the corresponding backend and provider.
The build no longer probes the SDK commit/SOC/backend or checks dynamic relocation; users must ensure the SDK matches the source code and configuration.
After a successful build, `version.info` is saved; at runtime, an SDK inconsistent with the build snapshot is still rejected.

The legacy/PI-on-chip mode of HNS1825 must match the real NIC firmware. Before building, you must explicitly set
`SHMEM_HNS_1825_PI_ON_CHIP=0|1`; automatic probing is no longer performed. This variable controls the CATCCOS kernel,
and the SHMEM library itself must also be built in the same mode, with the CMake option `ACLSHMEMI_HNS_1825_PI_ON_CHIP=0|1`.

This example is registered in the common examples list, requiring no separate build switch, and the compilation architecture remains `a5`.
Use `scripts/build.sh` to validate configuration values, pass the backend/firmware compilation parameters, and save the SDK version snapshot.
When switching to the XSCALE backend, set `SHMEM_RDMA_BACKEND=XSCALE` and `unset SHMEM_HNS_1825_PI_ON_CHIP`.
`build.sh` forcibly rebuilds the device library generated from header files; be sure to rerun it after modifying header files.

## Running

The following commands are all executed in the `examples/ascend950_hierarchical_alltoall` directory.
Each rank corresponds to one process and one NPU; the only positional parameter of `run.sh` is the device list of this machine;
currently consecutive `0,1,...,N-1` are supported, the number of participating cards on each machine must be the same, and the total number of ranks must not exceed 32.
The `PYTHON` interpreter on both ends needs PyTorch supporting `torch.float8_e4m3fn` installed, and the PyTorch versions of both ends must be consistent;
data generation uses the CPU and does not need `torch_npu`. `PYTHON=python3` by default, and it can be specified with `export PYTHON=/actual environment/bin/python3`.

### Single-Machine Run

```bash
NODE_RANK=0 NODE_COUNT=1 GROUP_SIZE=16 IPPORT='tcp://127.0.0.1:8788' \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

### Two Machines with 32 Cards

For the cross-machine launch method, refer to [SHMEM RDMA Multi-QP Demo](https://gitcode.com/cann/shmem/blob/v1.9.0/examples/rdma_qp_demo/README.md).
The two servers each use 16 NPUs, setting `NODE_RANK=0` and `NODE_RANK=1` respectively.
Both ends complete the build, and use the same source code version, RDMA backend, CSV cases, and QP count.

| Server | NODE_RANK | Local NPUs | Global ranks |
|---|---|---|---|
| A | 0 | 0–15 | 0–15 |
| B | 1 | 0–15 | 16–31 |

Set `RANK0_IP` to the actual IP of server A in the terminals of both ends, and then execute the following commands respectively.
`NODE_COUNT`, `GROUP_SIZE`, `IPPORT`, and `QP_NUM` must be consistent on both ends, and port `8788` should be idle and reachable from both ends.

```bash
# Server A
NODE_RANK=0 NODE_COUNT=2 GROUP_SIZE=16 IPPORT="tcp://${RANK0_IP:?Please set the IP of server A}:8788" \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

```bash
# Server B
NODE_RANK=1 NODE_COUNT=2 GROUP_SIZE=16 IPPORT="tcp://${RANK0_IP:?Please set the IP of server A}:8788" \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

Both ends complete startup before the SHMEM initialization timeout. Each rank uses MTE for this card, UDMA for the 15 same-machine peers,
and RDMA for the 16 cross-machine peers; by default, each peer uses qp0.
When adjusting the number of participating cards, both ends first rebuild with the same `GROUP_SIZE`, for example `GROUP_SIZE=2 bash scripts/build.sh`;
at runtime, modify both `GROUP_SIZE` and the device list, keeping the compiled value, the run value, and the number of participating cards on this machine consistent.

### Multi-QP Direct Function Verification

This example uses direct: sending directly to the target peer, without going through a relay. Keep the preceding build command unchanged,
and set the same `QP_NUM=1`, `2`, or `4` at startup on both ends; no recompilation is needed for each QP count.
The following uses QP=4 with two machines and 32 cards as an example, where `RANK0_IP` is still the actual IP of server A:

```bash
# Server A
QP_NUM=4 NODE_RANK=0 NODE_COUNT=2 GROUP_SIZE=16 \
    IPPORT="tcp://${RANK0_IP:?Please set the IP of server A}:8792" \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

```bash
# Server B
QP_NUM=4 NODE_RANK=1 NODE_COUNT=2 GROUP_SIZE=16 \
    IPPORT="tcp://${RANK0_IP:?Please set the IP of server A}:8792" \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

First verify the QP=1 baseline, and then change both ends to QP=2 and QP=4 at the same time; start the next round only after both ends of the previous round have exited.
The default CSV covers the single-round transfer of MTE, tail rounds in the m direction, and multi-round transfers, as well as whole-tensor sending of UDMA/RDMA; each case executes the kernel once, and verifies the received data, scale, and their padding element by element.
`QP_NUM` also applies to executing the binary directly, with unchanged positional parameters. Both ends must use the same QP count.
The multi-QP function needs to be verified on the target NPUs; adding QPs does not guarantee higher bandwidth.

### Function Test Results

The default CSV contains three cases. The following lists the startup information and case summary of server B:

```text
node=1/2 world=32 group=16 qp_num=1 logs=.../<timestamp>-node1-qp1
[PASS] m=64 n=64
[PASS] m=257 n=256
[PASS] m=1024 n=512
```

In each case, each rank prints the total number of ranks and the card count of each communication mode once before executing the kernel, including this card:

```text
[transport] rank=16 world=32 mte=1 udma=15 rdma=16 qp_num=1
```

The MTE card count includes this card, UDMA covers other cards in the same group, and RDMA covers cross-group cards; the sum of the three equals `world`.
This line is saved in the rank logs, and `run.sh` also outputs it to the terminal when summarizing the logs.

The per-rank verification result `PASS rank=N` is saved in `LOG_DIR/world32_m<m>_n<n>/rankN.log`.
`run.sh` waits for all processes of this machine and checks the exit codes and PASS; **all cases on both ends pass and both scripts return 0** counts as a complete pass.
When any rank fails, the script prints the rank logs of this machine and stops the following cases, avoiding continued reuse of the failed bootstrap session.

### Run Parameters

| Environment variable | Default value | Meaning |
|---|---|---|
| `NODE_RANK` / `NODE_COUNT` | 0 / 1 | Machine ID of this machine / number of servers |
| `GROUP_SIZE` | 16 at build time; the number of local cards at runtime | Consecutive rank group size; the compiled value and run value must be consistent |
| `QP_NUM` | 1 | Number of QPs per network peer; 1, 2, and 4 are supported; all ranks must be consistent |
| `IPPORT` | `tcp://127.0.0.1:8788` | bootstrap address; for cross-machine scenarios it must be the real address of rank 0 |
| `CSV_FILE` | `scripts/test_shapes.csv` | `m,n`, the rows and columns of each peer's matrix; m/n are positive and n is a multiple of 32 |
| `PYTHON` | `python3` | Python interpreter used for generation and verification |
| `LOG_DIR` | `scripts/logs/<timestamp>-node<N>-qp<Q>` | Rank logs of each case |

Binary parameters: `rank_size rank_id ip_port m n group_size data_path [device_id_list]`.
`run.sh` automatically generates the files of the local ranks for each case and passes `data_path`; the original script run commands remain unchanged.
Data is saved in `LOG_DIR/world<world>_m<m>_n<n>/data`:

| File | Content |
|---|---|
| `rank_<r>_a.bin` / `rank_<r>_a_scale.bin` | The data and scale that rank r sends to each peer |
| `golden_<r>.bin` / `golden_scale_<r>.bin` | The data and scale that rank r should receive from each source rank |
| `output_<r>.bin` / `output_scale_<r>.bin` | The actual reception result of the operator |

Files are arranged in ascending peer order, and each slot contains valid elements and alignment padding.
The generator uses a fixed seed per `(source, destination)`, and goldens are generated according to the AllToAll permutation;
the two machines generate only the files of their own local ranks, with no need for a shared directory or file copying.
The current generator corresponds to the E4M3/E8M0 default types of `main.cpp`; when changing the element types, the file generation method must be modified in sync.
Each case executes the kernel once, and `PASS rank=N` is printed only when the data, scale, and padding are all byte-by-byte identical.

## Verification and Troubleshooting

Execute the build and operator function verification on the target machine:

```bash
bash scripts/build.sh
GROUP_SIZE=16 bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

`run.sh` launches the operator according to `scripts/test_shapes.csv`, and `verify_result.py` compares the received data, scale, and their padding byte by byte,
and checks the exit code and PASS of each rank.

When initialization fails, `aclshmemx_init_attr failed: <code>` is only the outer return value; you need to check the preceding SHMEM internal errors.
This example writes errors directly to stderr and flushes immediately through the public log callback of SHMEM, and `run.sh` saves them
in each rank log, without depending on the independent log directory of SHMEM or `SHMEM_LOG_TO_STDOUT`.
By default, only ERROR/FATAL are printed; when the initialization process is needed, set the following before the original startup commands on both ends:

```bash
export SHMEM_LOG_LEVEL=INFO
```

| Symptom | Priority checks |
|---|---|
| `invalid ip_port` | The addresses on both ends must be complete `tcp://IP:port`, with no extra characters after the port |
| `Failed to connect to ...` | Whether rank 0 started and listens normally, whether the IPPORT of both ends is consistent, and whether TCP is reachable |
| `aclshmemx_init_attr failed` | The earliest `[shmem]` error in the rank logs, as well as the local XML, driver topology, and the actually loaded SDK |
