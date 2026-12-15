# Communication API end-to-end tests

These tests compile CATCCOS DSL kernels, launch them on NPUs in Ascend 950PR&950DT products,
and compare every rank's output with an exact CPU reference. No compiler,
device operation or SHMEM call is mocked.

`test_remote_copy_mte.py`, `test_remote_copy_udma.py`, and
`test_remote_copy_rdma.py` are standalone torchrun scripts. Each contains its own
kernels, case enumeration, initialization, comparisons, and cleanup; none imports
pytest or another test file.

Note: the MTE and UDMA example(i.e. `test_remote_copy_mte.py` and
`test_remote_copy_udma.py`) need UB(Unified Bus) link between devices, can
execute `npu-smi info -t topo` check hardware communication link between devices.

From `python/tla_dist_dsl`, after building/installing the DSL and the pinned
SHMEM package and activating the CANN/PyTorch/torch_npu environment:

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
ASCEND_RT_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
timeout --signal=TERM --kill-after=30s 180s \
torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_remote_copy_mte.py
```

Select any two available devices with `ASCEND_RT_VISIBLE_DEVICES`. More local
ranks are supported by increasing both the visible device list and
`--nproc-per-node`. All ranks must execute the same test selection in the same
order. The Gloo control process group has a 180-second timeout.
The external timeout above also limits device-level hangs; adjust it
for slower builds or larger rank counts.

Coverage:

- MTE GM→GM GET and PUT, both overwrite and atomic ADD.
- GM→UB GET and UB→GM PUT.
- Aligned tiles, tail columns, distinct padded source/destination row strides,
  static descriptors and dynamic shape/stride arguments.
- Repeated copies with explicit completion waits before UB reuse, and ordinary
  stores following atomic ADD to verify that atomic state is reset.
- Device `sync_all("mte")` visibility: a ring PUT is read back with GET inside
  the same kernel over three rounds, with two participating AIVs per rank.
- Source preservation and destination padding guards.
- Remote Int32 stores to the local PE and a directly mapped PE.
- BF16 GET/PUT on all four routes, including odd tail columns, dynamic row
  strides and compact UB→GM PUT. BF16 results are compared as 16-bit words to
  verify signed zeros, subnormals, infinities and NaN payloads without rounding.

Ordinary single-process pytest runs skip this directory before importing NPU
dependencies. Distributed runs skip if native bindings, SHMEM, the compiler or
hardware from Ascend 950PR&950DT products are unavailable. Compilation and numerical errors fail all
ranks together. Each rank uses its own temporary compilation cache, and SHMEM
allocations are freed before the process group is destroyed.

## Device sync, barrier and signal/wait

Run on two directly mapped Ascend 950 devices. Both AIVs enter each collective.
For each of six rendezvous, the issuing AIV writes a rank-specific marker and
reads the other PE's marker after synchronization. The test uses a newly created
two-PE team for `sync(team)`, `sync("mte", team)` and `barrier(team)`, and WORLD
for `sync_all()`, `sync_all("mte")` and `barrier_all()`.

Four request/reply cases exercise SET with each wait API and ADD with
`signal_wait`. Each PE checks the observed value and the entire buffer around
the signal at index 3. Peer ADD requires signed 32-bit P2P DMA_ADD support in
both directions. A separate local-PE ADD case exercises accumulation on both
devices even when the peer ADD case reports a skip.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
timeout --signal=TERM --kill-after=15s 180s \
torchrun --standalone --nproc-per-node=2 tests/end_to_end/test_sync_signal.py
```

Select a single case with `--case collectives`, `set/wait`, `set/wait_op`,
`set/signal_wait`, `local-add/signal_wait` or `add/signal_wait`.

## SHMEM pointer translation

`test_shmem_ptr.py` runs on two Ascend 950 devices with a direct PE
mapping. Each rank creates a symmetric FP32 tensor, translates `src.ptr + 1`
to its PE, and reads the second element through a tensor view. Rank 0 checks
for `101.0` and rank 1 checks for `1.0`, with sentinel checks on the remaining
output elements. The script runs the same kernel in AIV and mixed AIC/AIV modes.
The default pytest suite imports the kernel for IR and bitcode linkage checks.

From `python/tla_dist_dsl`, use the environment described above.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
ASCEND_RT_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
timeout --signal=TERM --kill-after=30s 180s \
torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_shmem_ptr.py
```

## Typed GET and PUT

From `python/tla_dist_dsl`, use the same environment and device selection as the
transport tests above. Each run compares Char, FP16, BF16, FP32, FP64 and all eight signed and unsigned integer
types against the host reference, including unchanged source and guard regions.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
torchrun --standalone --nproc-per-node=2 tests/end_to_end/typed_remote_copy.py --transport mte
torchrun --standalone --nproc-per-node=2 tests/end_to_end/typed_remote_copy.py --transport udma
```

For RDMA, select RDMA-capable devices and a matching RDMA-enabled SDK. For a
two-host run, execute this on both hosts with the same `MASTER_ADDR` and
`MASTER_PORT`, and `NODE_RANK` set to 0 and 1, respectively.

```bash
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/end_to_end/typed_remote_copy.py --transport rdma
```

Each transport runs 26 cases (13 payload names × GET/PUT). RDMA and UDMA
exercise QP0 and QP1 within each case. Cross-host RDMA data validation
requires devices with a configured RDMA link.

## Remote copy coverage and backend requirements

MTE kernels launch one AIC and its two paired AIVs, selecting the mixed SHMEM
hardware core barrier template used by the fused example. Only sub-block 0
copies data; both AIVs join every device barrier.

MTE atomic PUT tests require P2P DMA_ADD support between the selected devices.
MTE cases include three atomic PUT copy geometries and the PUT
variant of the atomic-state reset test.

Build CATCCOS with `build.sh` and install its pinned `cann-shmem` dependency.
CATCCOS uses the XSCALE or HNS_1825 backend selected by SHMEM at import time,
as described in the [build instructions](../../README.md#dependencies-and-build).
Engine selection and Host barriers use SHMEM's public Python bindings, with
one transport per process group. From `python/tla_dist_dsl`, using the
environment described above:

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
ASCEND_RT_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
timeout --signal=TERM --kill-after=30s 420s \
torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_remote_copy_rdma.py

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
ASCEND_RT_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
timeout --signal=TERM --kill-after=30s 420s \
torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_remote_copy_udma.py
```

RDMA needs configured interfaces on every selected device; UDMA needs device
UDMA support. Two ranks cover all current cases. Initialization failures fail the run.

- RDMA/UDMA cover GET/PUT, AIV and mixed-AIV, static/dynamic layouts, padded
  tails, GM storage offsets and UB tile offsets. UDMA submits through MTE3.
- Ordinary cases use a zero-offset UB scratch: 128 bytes for RDMA and 256 bytes
  for UDMA, both 32-byte aligned. Each transport has one `boundary/ub-offset`
  case that passes the second row of a larger UB allocation.
- Batch cases submit two copies per quiet for three rounds and read both results
  inside the kernel. PUT receivers read after all senders quiet and join a rank barrier.
- Other cases cover mixed GET/PUT, GET-to-PUT dependencies, empty copies and
  repeated quiet. All cases compare against CPU references and check padding and sources.

Use `--list` to list cases without initializing SHMEM or an NPU, and
`--case SUBSTRING` to filter them. These options require the DSL package and native bindings.

```bash
python tests/end_to_end/test_remote_copy_mte.py --list
python tests/end_to_end/test_remote_copy_rdma.py --list
python tests/end_to_end/test_remote_copy_udma.py --list --case basic/mte3/put
# With the same NPU environment as above:
torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_remote_copy_mte.py --case gm-to-gm/copy
torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_remote_copy_udma.py --case batch-one-quiet
```

Rank 0 prints RUN/PASS/FAIL and final counts.
The first failed case stops the run with a nonzero status; resources are cleaned up.

Large contiguous segments are split into NBI requests: RDMA fits at most
`UINT32_MAX / sizeof(T)` whole elements in one request, where `T` is FP32 or
BF16. UDMA uses at most 256 MiB per request. Contiguous tiles are merged before
splitting and padded tiles are split within each row. The caller still issues quiet for completion.

In the earlier integer `event_id` validation run, all 27 MTE and 23 UDMA
cases in that suite passed. The MTE double-buffered Matmul-ReduceScatter
example also passed on both ranks with its default dimensions.
All 14 RDMA kernels lowered and linked for XSCALE and both HNS_1825 PI modes
(42 device binaries). RDMA device execution remains pending: the installed
SHMEM lacks RDMA v2 support, so `aclshmemx_set_qp_num` returned
`ACLSHMEM_NOT_SUPPORTED` (`-100`) before initialization.

HNS_1825 submission-side CQ polling requires a separate hardware acceptance run.
The existing batch case submits 16 requests before each quiet, which does not
guarantee a full queue. With `D = min(SQ.depth, CQ.depth)` from the actual SHMEM
queue context, reuse `quiet_observe` with `MultiSubmitRemoteCase.count` set to
at least `ceil((D - 9) / 8)`: each padded 8-row tile produces eight requests,
and HNS polls when `head - tail + 10 >= D`. Then quiet and compare all results.
This keeps the default case count unchanged.

RDMA/UDMA tests use `shmem.aclshmemx_init_attr` with the ROCE or UDMA engine
and configure two queues with `shmem.aclshmemx_set_qp_num(engine, 2)`.
See the [SHMEM Python API guide](../../README.md#host-side-shmem-api).
The `multi-qp/` cases
run two AIVs against the same PE, using sub-block indices 0 and 1 as their
QPs and checking both destination tiles. These cover GET and PUT with separate queue indices.
Submission and quiet share the same transport-specific parameters. Other cases use QP 0.

## Device PE queries

On four available Ascend 950 NPUs, run the following from `python/tla_dist_dsl`.
Both AIV and MIX kernels check WORLD, INVALID, and the team containing WORLD ranks 1 and 3.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 torchrun --standalone --nproc-per-node=4 tests/end_to_end/test_device_pe_queries.py
```
