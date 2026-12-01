# Communication API end-to-end tests

These tests compile CATCCOS DSL kernels, launch them on NPUs in Ascend 950PR&950DT products,
and compare every rank's FP32/BF16 output with an exact CPU reference. No compiler,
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
- GM→UB GET and UB→GM PUT, explicit and inferred modes.
- Aligned tiles, tail columns, distinct padded source/destination row strides,
  static descriptors and dynamic shape/stride arguments.
- Repeated copies with explicit completion waits before UB reuse, and ordinary
  stores following atomic ADD to verify that atomic state is reset.
- Device `barrier_all()` visibility: a ring PUT is read back with GET inside
  the same kernel over three rounds, with two participating AIVs per rank.
- Source preservation and destination padding guards.
- Remote Int32 stores to the local PE and a directly mapped peer.
- BF16 GET/PUT on all four routes, including odd tail columns, dynamic row
  strides and compact UB→GM PUT. BF16 results are compared as 16-bit words to
  verify signed zeros, subnormals, infinities and NaN payloads without rounding.

Ordinary single-process pytest runs skip this directory before importing NPU
dependencies. Distributed runs skip if native bindings, SHMEM, the compiler or
hardware from Ascend 950PR&950DT products are unavailable. Compilation and numerical errors fail all
ranks together. Each rank uses its own temporary compilation cache, and SHMEM
allocations are freed before the process group is destroyed.

## SHMEM pointer translation

`test_shmem_ptr.py` runs on two Ascend 950 devices with a direct peer
mapping. Each rank creates a symmetric FP32 tensor, translates `src.ptr + 1`
to its peer, and reads the second element through a tensor view. Rank 0 checks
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

## Remote copy coverage and backend requirements

MTE kernels launch one AIC and its two paired AIVs, selecting the mixed SHMEM
hardware core barrier template used by the fused example. Only sub-block 0
copies data; both AIVs join every device barrier.

MTE atomic PUT tests require P2P DMA_ADD support between the selected devices.
All 37 MTE cases run, including three atomic PUT copy geometries and the PUT
variant of the atomic-state reset test.

Build CATCCOS with `build.sh` and install the SHMEM Python package from the
submodule. For RDMA, first build SHMEM with RDMA enabled and its XSCALE or
HNS_1825 backend selected. CATCCOS reads that configuration automatically,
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

- Case counts: MTE 27, RDMA 14, UDMA 23.
- RDMA/UDMA cover GET/PUT, AIV and mixed-AIV, static/dynamic layouts, padded
  tails, GM storage offsets and UB tile offsets; UDMA covers both WQE pipes.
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
python tests/end_to_end/test_remote_copy_udma.py --list --case basic/s/put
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
SDMA device lowering is unimplemented.

Integer `event_id` validation:
all 27 MTE and 23 UDMA cases passed. The MTE double-buffered Matmul-ReduceScatter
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

RDMA/UDMA tests use `ShmemRuntime(..., qp_num=2)`. The `multi-qp/` cases
run two AIVs against the same peer, using sub-block indices 0 and 1 as their
QPs and checking both destination tiles. These cover GET/PUT, including both
UDMA WQE pipes; other cases use the default QP 0.
Submission and quiet share `CopyParams` in the multi-QP kernels.

Frontend tests check that MTE ignores both nonzero constant and runtime QP values.


## Synchronization suites

`test_sync.py` covers AUTO/MTE arrival and selected-domain completion, AUTO
normal/prefetch/query cache probes, typed 9×6 waits with immediate raw snapshots,
nonzero descriptor offsets, SET/ADD writers and 100-round two-slot publication.
Its resource cases check SET/ADD/AUTO limits and MTE/wait budget preservation.
`test_sync_udma.py` checks actual UDMA control traffic: public uint64 atomic SET
and GE wait in the independent-arena dissemination protocol. QP0 GET/PUT uses
AUTO or explicit UDMA barriers, with source reuse, QP1 interlock, each-AIV MTE
observation and guards. Publication remains a separate completed-UDMA-payload /
MTE-signal protocol; it does not claim UDMA signal support.

Use `--list` and glob `--case` for the actual manifest. Protocol cases support
`--world-size 1`, `2` or `3`; torchrun must use that rank count. Normal/icache,
single AIV carrier and real C1V1/C1V2 MIX share one kernel body and verify real
MMAD results. Every actual AIV publishes delayed per-rank data, snapshots each
peer immediately after UDMA arrival, and joins another collective before data
reuse. A persistent epoch, round slots and padding are checked only after the
harness explicitly completes the device work. Tests seed high uint64 epochs
and reach MAX legally; the MAX case is last because another advance must fail.

```bash
torchrun --standalone --nproc-per-node=2 tests/end_to_end/test_sync.py
torchrun --standalone --nproc-per-node=2 tests/end_to_end/test_sync_udma.py --world-size 2
torchrun --standalone --nproc-per-node=3 tests/end_to_end/test_sync_udma.py --world-size 3
```

Set `VQR_SYNC_EVIDENCE_DIR` to a unique job directory to retain each rank's
actual compiler cache, ELF, lowered MLIR, manifest and compiled/launched JSONL.
RUN/DEVICE_PASS/PASS records are each written as one short write, and
`cases.jsonl` independently records each rank's successful case/launch count.
`cache-trace.jsonl` records actual memory lookups, manifest reads and HIVMC
commands; native load/function JSONL records the original ACL calls. Tracing
wrappers are restored in `finally`. Keep original compiler execve evidence.

Run the cache subset again in a new process with the same evidence directory
for cross-process disk-cache restoration. `VQR_SYNC_CACHE_EXPECT=fresh` or
`disk` checks the first actual path. UDMA protocol cache cases also exercise
in-process memory/disk hits, another binary and the original binary again.
A controlled internal-ABI experiment keeps arena A alive while registering a
fresh generation B, launches the same artifact and checks that A is unchanged.
This is test instrumentation, not a public arena replacement API. It verifies
that cached binders resolve the current address and preserve the interleaved
user i32/i64/i32 witness after the actual C++ tail insertion.
`--iterations` is only a development probe override; frozen acceptance uses
the default100 iterations. Compilation/CPU checks do not establish device PASS.
The existing UDMA copy suite separately retains BF16 GET/PUT raw-bit cases.

`sync_negative.py --case wait-never`, `missing-rank` and `udma-missing-rank`
are isolated expected-nonreturn cases with an external timeout. Initialization
and compilation finish before EXPECTED_HANG;124 alone proves nothing. Require
the armed ranks, bounded observation and no NEGATIVE_COMPLETED marker.
`--case epoch-overflow` uses UDMA initialization and a controlled MAX seed,
prints EXPECTED_REJECTION, then attempts one advance. Device rejection is
preserved as a nonzero/error result with NEGATIVE_REJECTED where observable;
inspect the real trap/error and arena evidence rather than accepting any124.
All negative jobs are excluded from the positive manifest and run separately.
