# CATCCOS TLA_DIST DSL

The Matmul-ReduceScatter example supports Ascend 950PR&950DT products:
`examples/fusion_ops/matmul_reduce_scatter.py`. For rank `r`, its output is
`sum(A_p @ B_p for p in ranks)[r * (M / world_size):(r + 1) * (M / world_size), :]`.
Inputs use matching FP16 or BF16 dtypes and row-major or column-major layouts;
output and communication use FP32. M must be divisible by the rank count.

The [DeepEP MegaMoE example](examples/mega_moe/README.md) fuses routing,
SHMEM dispatch, A8W4 routed experts, optional rank-local A8W8 shared experts, BF16 SwiGLU, MXFP8 quantization, and
weighted Unpermute into a single MIX kernel launch.

Compute operations and types come from the pinned `catlass.tla` package.
CATCCOS owns the `tla_dist` MLIR dialect, communication lowering, SHMEM device
bitcode, compiler/launch adapter, and SHMEM host lifecycle.

The device communication functions below are available under `catccos.tla_dist`
both in their respective modules and directly at the package level.

The `pe` argument identifies the target processing element by rank. It accepts
a Python integer or an integer computed in the kernel, such as
`(rank + 1) % world_size`. Device calls receive the rank as an `i32`.

- In the AIV scalar body, `rma.get_nbi(dst, src, pe, params)` reads `src` on PE `pe` into local `dst`.
  `rma.put_nbi(dst, src, pe, params)` writes local `src` to `dst` on PE `pe`.
  The frontend emits `tla_dist.get_nbi` for reads and `tla_dist.put_nbi` for writes.
  Source and destination tensors must have matching dtypes and RowMajor layout
  with unit column stride. Row padding and dynamic row strides are supported.
  Choose one of the three `RemoteCopyParams` subclasses exported by
  `tla_dist.params`. Their `ub_workspace` and `event_id` follow the route table below.
  * `MTERemoteCopyParams(atomic_mode=NONE, compact=False, ub_workspace=None, event_id=None)`
    supports the payload types listed below. For GM→GM, both directions use UB
    staging. For GM→UB use GET, and for UB→GM use PUT. FP32 copies into GM
    support ADD. Compact UB→GM PUT uses byte-packed rows and requires NONE.
  * `UDMARemoteCopyParams(atomic_mode=NONE, qp_idx=0, ub_workspace=None, event_id=None, *, action=Action.IMMEDIATE, submit_state=None)`
    by default uses the 256-byte UB workspace to build a work queue entry for each GET or PUT.
    MTE3 copies the entry to the send queue using the supplied event ID. UDMA
    then transfers the data between the local and remote GM buffers.
  * `RDMARemoteCopyParams(atomic_mode=NONE, qp_idx=0, ub_workspace=None, event_id=None)`
    posts GM→GM requests and requires a 128-byte UB workspace and event ID.
    Both network transports support runtime queue indices and require `AtomicMode.NONE`.
- `collective.sync(transport="auto", team=None)` waits for team participation.
  Pass a live SHMEM team handle returned by team creation. A PE rank identifies
  an individual process and can numerically coincide with a different team handle.
  Explicit RDMA team collectives treat `ACLSHMEM_TEAM_INVALID` (-1) as a no-op
  and trap on an out-of-range handle or an empty local team slot.
  Omit the team for WORLD, or use `sync_all(transport="auto")`. In auto mode,
  ACLSHMEM synchronizes the local AIVs and checks direct MTE reachability to
  every other team member. With full direct reachability it uses the MTE
  collective. Otherwise AIV block 0 exchanges signals using each PE's MTE
  or RDMA route and the local AIVs rendezvous again. Use explicit `mte` for a
  directly connected team or `rdma` for the RDMA team signal exchange.
  Pending copies require their own completion wait before their data is consumed.
- `collective.barrier(transport="auto", team=None)` first synchronizes the
  local AIVs. AIV block 0 executes ACLSHMEM quiet, including a local
  `PIPE_ALL` barrier and completion waits for reachable backends, before
  the team performs auto sync. For RDMA this quiet covers QP 0. An explicit
  `rdma` barrier drains all RDMA QPs to other team members before the signal
  exchange. `barrier_all(transport="auto")` uses WORLD. Both team APIs accept
  the team handle as their sole positional argument. UDMA provides per-PE
  and per-QP quiet. The collective transports are `auto`, `rdma`, and
  (for sync only) `mte`.
- `direct.my_pe()` and `direct.n_pes()` return the calling PE's WORLD rank and the WORLD size.
  `direct.team_my_pe(team)` and `direct.team_n_pes(team)` return the rank and size within a live
  SHMEM team, or `-1` for `ACLSHMEM_TEAM_INVALID`. All four read initialized SHMEM state and
  return a runtime `tla.Int32` without synchronization. Use them in the scalar body of `tla.vector()` or in a
  nested `tla.vec.func(mode="simt", ...)` on AIV and MIX kernels.
- `direct.signal_op(signal_var, signal_val, signal_op, pe)` updates a symmetric Int32 GM word
  on the PE. For `signal_op`, pass `tla_dist.SignalOp.SIGNAL_SET` to write the value or
  `tla_dist.SignalOp.SIGNAL_ADD` to add it. Both enum members are also exported
  as `tla_dist.SIGNAL_SET` and `tla_dist.SIGNAL_ADD`. The backend determines
  which operations it supports.
  `direct.signal_wait(signal_var, signal_op, signal_val)` waits on a local Int32 word and
  returns the observed Int32.
- `direct.wait_op(signal_var, signal_op, signal_val)` and `direct.wait(signal_var, signal_val)` wait on a
  local GM word (signed/unsigned 8-, 16-, 32-, 64-bit integer or Float32).
  All four signal and wait operations take a GM Tensor and address the first
  element of its view. To select another word, pass a tile view starting at
  that word, e.g. `tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, i))`.
  For `signal_wait` and `wait_op`, pass a `tla_dist.ComparisonType` member as `signal_op`.
  The six members are `CMP_EQ`, `CMP_NE`, `CMP_GT`, `CMP_GE`, `CMP_LT` and
  `CMP_LE`, also available directly as in `tla_dist.signal_wait(word, tla_dist.CMP_EQ, 7)`.
  `wait(signal_var, signal_val)` returns when the first element differs from `signal_val`. Call the signaling and collective APIs in the scalar body of
  `tla.vector()`. RDMA collectives and signal updates can use the UB scratch
  and event ID configured in ACLSHMEM. Keep those resources separate from
  live kernel buffers and events when the backend uses them.
- `direct.quiet(pe, params)` waits for outstanding transfers to `pe` on
  `params.qp_idx`. Pass the same `UDMARemoteCopyParams` or `RDMARemoteCopyParams`
  used for GET or PUT, or construct parameters for the same transport and queue. RDMA quiet uses the workspace and event ID in the
  parameters. UDMA quiet uses only the queue index.

- `mem.shmem_ptr(ptr, pe)`: translate a pointer into the local SHMEM symmetric
  device heap to the corresponding GM pointer on a world PE. The result
  retains the input pointer's pointee dtype and declared byte alignment, and
  can back a tensor view.
  To write one Int32 to a PE while bypassing DCache, use
  `tla.arch.store_bypass_dcache(tla_dist.shmem_ptr(dst, pe), value)`.
  The translated address must be 4-byte aligned after any pointer arithmetic.
  Both the AIV scalar body and SIMT vector functions support `shmem_ptr`.
  Use a directly accessible PE mapping and synchronize subsequent accesses.
  See [scalar and SIMT remote memory access](#scalar-and-simt-remote-memory-access) for group copies and completion.

RDMA and UDMA support GM→GM GET/PUT on AIV and mixed-AIV kernels with explicit
synchronization. CATCCOS uses the RDMA backend selected by SHMEM in the current process.

| Ascend 950 copy payload | MTE GM→GM GET/PUT and GM↔UB | UDMA GM→GM GET/PUT | RDMA GM→GM GET/PUT |
| --- | --- | --- | --- |
| Float16, BFloat16, Float32, Float64 | Yes | Yes | Yes, RDMA build |
| Char, Int8/16/32/64, UInt8/16/32/64 | Yes | Yes | Yes, RDMA build |
| Bool, packed sub-byte, FP8 | Unsupported | Unsupported | Unsupported |

Copies preserve the original bits and require matching source and destination types.
Use `tla_dist.Char` for character bytes (an alias of `tla.Int8`). The 13 public payload names
use 12 MLIR element types. Float64 copies preserve all 64 bits, including NaN payloads.
Atomic ADD remains limited to non-compact FP32 MTE copies with a GM destination.
The [typed GET/PUT tests](tests/end_to_end/README.md#typed-get-and-put) cover edge bit patterns, padded rows, guard regions and multiple QPs.

RDMA/UDMA split large contiguous segments into NBI requests. RDMA requests
contain at most `UINT32_MAX / sizeof(T)` whole elements,
matching the XSCALE/HNS_1825 WQE byte-length field; UDMA requests contain at
most 256 MiB. Contiguous tiles are merged before splitting; padded tiles
are split within each row without copying padding. The helper adds no quiet;
the caller waits for all submitted chunks through `quiet`.

| Route / submission | UB scratch | Reserved directions for `event_id` |
| --- | --- | --- |
| MTE GM→GM | Matching dtype; rows padded to 32 B | MTE2→MTE3 |
| MTE GM↔UB | None | None |
| RDMA GM→GM / quiet, XSCALE | 128 B control workspace | SCALAR→MTE3, MTE3→SCALAR |
| RDMA GM→GM / quiet, HNS_1825 | 128 B control workspace | SCALAR→MTE3, MTE3→SCALAR, MTE2→SCALAR |
| UDMA GM→GM (MTE3 submission) | 256 B immediate, 64 B per WQE for explicit groups | SCALAR→MTE3, MTE3→SCALAR |
| UDMA quiet | None | None |

`event_id` is a compile-time integer in `[0, 8)`. Supply it together with UB
scratch for GM→GM copies and RDMA quiet. MTE GM↔UB copies omit both. Control
workspaces may use UInt8. RDMA/UDMA lowering checks the scratch tile's 32 B
alignment and contiguous capacity; the caller manages its lifetime.

Before lowering communication operations, CATCCOS records reserved event IDs
by pipe direction on the module. The CATLASS flag allocator skips those IDs
when assigning automatic flags. Communication lowering
passes the integer ID directly to the device helper. Explicit reuse of the same
direction and ID remains the caller's responsibility; CATCCOS does not check it.

For MTE GM→GM copies, the helper uses the ID to synchronize MTE2→MTE3 staging
through UB. The caller chooses separate IDs for double-buffered UB slots and
uses ordinary MTE3→MTE2 flags to wait before reusing each slot. RDMA/UDMA
submissions on the same AIV may reuse one ID: submission completes its local
pipeline synchronization before returning, while the GM data transfer may
remain in flight until `quiet` completes.

All communication operations require a `tla.vector()` region. For example:

```python
copy_done = tla.flag("copy_done", tla.pipes.MTE3, tla.pipes.MTE2)
with tla.vector():
    params = tla_dist.params.MTERemoteCopyParams(
        atomic_mode=tla.params.AtomicMode.ADD, ub_workspace=scratch, event_id=0
    )
    tla_dist.get_nbi(dst, src, pe, params)
    tla.set_flag(copy_done)
    tla.wait_flag(copy_done)
```

`get_nbi` and `put_nbi` submit transfers asynchronously. The caller arranges
completion waits, scratch reuse, remote readiness and cross-rank visibility.
The MTE GM→GM helper only synchronizes its internal MTE2→MTE3 staging edge;
it does not allocate another event for the reverse direction or wait for
the final store. For an 8×13 FP32 tile, staging needs 8×16×4 = 512 B.
RDMA/UDMA callers use `quiet` before consuming GET results, reusing payload
buffers, or notifying a PUT receiver.

For direct UDMA, share one device state between two fixed action configurations.
Create it in the scalar body of `tla.vector()`. Each active group must keep the
same direction, PE, QP, event and contiguous 32-byte aligned UB workspace.

```python
from catccos.tla_dist import direct, params, rma

with tla.vector():
    state = params.SubmitState()
    defer = params.UDMARemoteCopyParams(
        qp_idx=qp, ub_workspace=control, event_id=0, action=params.Action.DEFER, submit_state=state
    )
    submit = params.UDMARemoteCopyParams(
        qp_idx=qp, ub_workspace=control, event_id=0, action=params.Action.SUBMIT, submit_state=state
    )
    rma.put_nbi(dst0, src0, pe, defer)
    rma.put_nbi(dst1, src1, pe, submit)
    direct.quiet(pe, submit)
```

GET uses the same sequence. `DEFER` stages every physical segment. `SUBMIT`
includes its own nonempty tile and publishes on the last segment. Reserve
64 bytes per physical request, including padded rows and 256 MiB splits.
The group must be smaller than the SQ depth. An empty DEFER does nothing.
In a device loop, choose a fixed action at each call site and explicitly
submit the last nonempty tile. The DSL never flushes a full buffer implicitly.
Use separate states, events and disjoint workspaces for simultaneously open
queues. Keep the workspace allocation exclusive until SUBMIT returns.
Submit before blocking GET/PUT calls that use SHMEM-managed scratch and
before automatic barriers that can quiet QP 0. Wait with `quiet` before consuming
GET data or reusing PUT sources. An unsubmitted group at quiet or scope exit
is an error.

Use `catccos.tla_dist.compile`
to lower communication operations and launch with `block_num=<AIC count>`.
Pass kernel samples positionally or by keyword, as with `tla.compile`. For an
existing sequence of samples, use `tla_dist.compile(kernel, *samples)`.
The example retains two-stage workspace and compute buffers, AIC/AIV
handshakes, M/N/K tails, dynamic tensor arguments, and tiling/swizzle parameters
from the reference branch. Parameters are in `examples/common/params.py`.

## Dependencies and build

From the CATCCOS repository root, initialize the pinned sources:

```bash
git submodule update --init 3rdparty/catlass 3rdparty/shmem
git -C 3rdparty/catlass submodule update --init --recursive python/tla_dsl/3rdparty/AscendNPU-IR
```

Use the Catlass revision pinned by this repository and the AscendNPU-IR
revision pinned by Catlass. Any prebuilt AscendNPU-IR
installation must match that pinned revision.

The native build uses headers from the pinned SHMEM submodule. At first import,
the installed `cann-shmem` wheel supplies the device headers for BC compilation and the host runtime.
NPU execution also requires compatible PyTorch and `torch_npu` installations.

Build the checked-out AscendNPU-IR following Catlass's
[build guide](https://gitcode.com/cann/catlass/blob/76946bb3feb6efef4efb204a74fff44196b73c14/python/tla_dsl/docs/zh/dsl_development/build_guide/ascend_npu_ir.md).
Apply the pinned Catlass patches once before configuring it. From the CATCCOS repository root:

```bash
export CATLASS_DSL_ASCENDNPU_IR_ROOT="$PWD/3rdparty/catlass/python/tla_dsl/3rdparty/AscendNPU-IR"
bash 3rdparty/catlass/python/tla_dsl/tools/patches/apply_patch.sh
```

The visibility patch removes `-fvisibility=hidden` so Catlass's native Python
bridge can resolve LLVM/MLIR symbols. Existing AscendNPU-IR builds configured
with that flag must be reconfigured, rebuilt and installed after patching.

The `ascend-catccos` distribution provides `catccos.tla_dist` and depends on
`ascend-catlass` and `cann-shmem==1.9.0.post20261214`. From `python/tla_dist_dsl`, with CANN activated:

```bash
python -m pip install "pybind11==2.13.6"
export ASCEND_HOME_PATH=/path/to/cann
bash build.sh
python -m pip install -e .
```

`bash build.sh --clean` removes the local DSL build and packaging artifacts
and rebuilds both the pinned CATLASS DSL and CATCCOS DSL.

Use `catlass.tla.compile` for pure compute kernels. Use `catccos.tla_dist.compile`
when the specialized frontend IR contains a `tla_dist` operation. This entry
enables the communication passes and supplies the matching SHMEM bitcode to
`hivmc-a5`. Both entries infer the core type
from lowering and read `CATLASS_DSL_CACHE`, `CATLASS_DSL_CACHE_DIR`,
`CATLASS_DSL_FORCE_RECOMPILE` and `CATLASS_DSL_PRINT_IR` from the environment.
Set these before starting Python. On the first `import catccos` with CANN activated,
CATCCOS compiles both SHMEM bitcodes under `catccos/` in the CATLASS BC cache
(`$CATLASS_DSL_CACHE_DIR/bc` when set). Concurrent ranks share one build.
Later processes reuse it when the helper sources, explicitly tracked headers, generated type table, RDMA flags and
toolchain match. CATCCOS uses
the same `ccec` and `llvm-link` as CATLASS, both from `$ASCEND_HOME_PATH/bin`.
If precompilation fails, the package can still be imported. Communication kernel
compilation requires the cached templates. After fixing the environment, run
`python -c "import catccos"` in a fresh process to populate the cache.

The same wheel supports XSCALE and HNS_1825 on Ascend 950. Set any SHMEM
provider configuration (such as `IBV_EXTEND_DRIVERS`) before importing either package.
CATCCOS reads SHMEM's selected backend once per process and uses it for both
device bitcode and MLIR lowering. If the backend is unavailable, explicit RDMA
operations fail during lowering. MTE and direct UDMA remain available.

For HNS_1825, CATCCOS runs `hinicadm5 info` and `hinicadm5 version -i <card>`.
Each card uses PI-on-chip when both the NPU firmware and hiroce5 driver versions
exceed 30.5.1.36. Only a complete set of legacy cards selects
`ACLSHMEMI_HNS_1825_PI_ON_CHIP=0`. Mixed modes or incomplete detection produce
a warning and select 1, matching SHMEM's build policy. Use a host runtime
compatible with the deployed firmware. The mode is part of the BC cache key.

Install the CATLASS wheel built from the pinned submodule together with the
CATCCOS wheel. The native communication extension uses that CATLASS MLIR runtime.
By default CATCCOS passes the live module to the CATLASS bridge. The bridge extracts the
launch ABI and metadata for Python. Use `TlaDistCompile input.mlir -o lowered.mlir`
for file-based lowering. For offline RDMA lowering, set the module string
attribute `tla_dist.rdma_backend` or pass `--rdma-backend=XSCALE` or
`--rdma-backend=HNS_1825` to the CLI. The module attribute takes precedence.

### Host-side SHMEM API

Import `shmem` where the application initializes its devices.
Use `shmem-config --diagnose` to check the installation.

The `catccos.tla_dist.distributed` module and its runtime and error classes
were removed. Migrate host calls to these public SHMEM APIs:

| Former call | SHMEM Python API |
| --- | --- |
| `configure_store_tls(enabled, tls_info)` | `shmem.set_conf_store_tls(enabled, tls_info)` |
| `get_unique_id()` | `shmem.aclshmem_get_unique_id()` returns raw bytes |
| `initialize()` for MTE | `shmem.aclshmem_init_using_unique_id(rank, world_size, heap_bytes, uid)` |
| `initialize()` for RDMA/UDMA | `shmem.aclshmemx_init_attr(shmem.InitMode.UNIQUEID, attr)` with the attributes below |
| `symmetric_tensor(shape, dtype)` | `shmem.aclshmem_create_tensor(shape, dtype, device_id)` |
| `free(tensor)` | `shmem.aclshmem_free_tensor(tensor)` |
| `finalize()` | `shmem.aclshmem_finalize()` |
| `barrier_all()` | `shmem.aclshmem_barrier_all()` |
| `barrier_all_on_stream(stream)` | `shmem.aclshmemx_barrier_all_on_stream(int(stream.npu_stream))` for a torch NPU stream |
| `ffts_config` | `shmem.get_ffts_config()` |

Each process selects its local device before calling SHMEM. Check that TLS
setup returns zero. Rank 0 generates a UID and distributes the exact returned
bytes through the host control group. Pass the global rank, world size, heap
bytes per PE and UID to MTE initialization. Check that initialization returns
zero on all ranks before allocating symmetric tensors.

RDMA and UDMA use `shmem.UniqueId.from_bytes(uid)` and `shmem.InitAttr()`.
Call `shmem.aclshmemx_set_attr_uniqueid_args(rank, world_size, heap_bytes, native_uid, attr)`
then `shmem.aclshmemx_set_qp_num(engine, qp_num)`, checking each return code.
Use `shmem.OpEngineType.ROCE` for RDMA or `shmem.OpEngineType.UDMA` for UDMA.
Set `attr.option_attr.data_op_engine_type = engine` before calling
`shmem.aclshmemx_init_attr`. Use the same QP count on every rank and keep
`0 <= qp_idx < qp_num`. Each `(pe, qp_idx)` is submitted and waited on
sequentially by one AIV. UDMA QP APIs require `ACLSHMEM_RELAY_SUPPORT=OFF`.

Allocate the same shapes and dtypes in the same order on every rank.
After all ranks confirm device work has finished, free the original tensors
in reverse allocation order, check the status from finalize, then destroy
the host process group. The two barrier APIs and tensor free return `None`.
For graph capture, queue the stream barrier before the kernel on the same
ACL stream.

For two nodes using UDMA within each node and RoCE between nodes, configure
the SHMEM Python binding directly. On each rank, select the local device first
and pass the same rank-0 TCP endpoint, symmetric heap size and QP count.

```python
import shmem

attr = shmem.InitAttr()
attr.my_rank, attr.n_ranks = rank, rank_size
attr.local_mem_size, attr.ip_port = heap_bytes, ip_port
attr.option_attr.sockFd = -1
engines = shmem.OpEngineType
for engine in (engines.UDMA, engines.ROCE):
    status = shmem.aclshmemx_set_qp_num(engine, qp_num)
    if status != 0:
        raise RuntimeError(f"Setting QP count for {engine} failed: {status}")
attr.option_attr.data_op_engine_type = engines(int(engines.UDMA) | int(engines.ROCE))
attr.runtime_config.udma_shared_jetty = shmem.ConfigState.DISABLED
status = shmem.aclshmemx_init_attr(shmem.InitMode.DEFAULT, attr)
if status != 0:
    raise RuntimeError(f"SHMEM initialization failed: {status}")
```

The application owns the SHMEM allocations and calls `shmem.aclshmem_finalize()`
after all ranks finish communication and release their symmetric buffers.

CATLASS selects the per-core templates, including the print and icache variants.
For communication kernels, CATCCOS adds one cached SHMEM bitcode file to
`hivmc-a5 --link-aicore-bitcode`: `shmem.aiv.c310.bc` for AIV or
`shmem.mix_aiv.c310.bc` for MIX. The mixed-AIV SHMEM bitcode uses
`-D__CCE_AICORE_ENABLE_MIX__=1` to select SHMEM hardware synchronization through
`AscendC::SyncAll<true>()` while retaining ordinary AIV code generation and
plain C ABI exports. The final HIVMC invocation performs mixed-kernel code
generation. In a source checkout, restart Python after editing device helpers.
Rerun `build.sh` after changing the remote-copy type table.

The root CMake build also supports `-DCATCCOS_ENABLE_TLA_DIST_DSL=ON` and target
`tla_dist-compiler`. CMake accepts `CATLASS_TLA_DSL_ROOT` and
`TLA_DIST_DSL_SHMEM_ROOT` for compatible external source trees. `build.sh` uses
the pinned Catlass submodule and defaults to `3rdparty/shmem` for native
headers unless you set `TLA_DIST_DSL_SHMEM_ROOT`.
Source builds can use the configured headers for offline BC compilation when
the installed package lacks device headers. A shared `CATLASS_DSL_PREBUILT_ASCENDNPU_IR`
override is available for a matching external build and forwarded to Catlass's source/install settings; these can also be
set individually with `CATLASS_DSL_ASCENDNPU_IR_ROOT` and
`CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`. Set `TLA_DIST_DSL_COMPILE` for an external compiler
executable. The nested editable install defaults to `PIP_NO_BUILD_ISOLATION=false`.

## Run the example

From `python/tla_dist_dsl`:

```bash
# Generate frontend IR without initializing a device or SHMEM.
python examples/fusion_ops/matmul_reduce_scatter.py --dump-tlair

# Two local ranks on physical devices 2 and 5.
ASCEND_RT_VISIBLE_DEVICES=2,5 torchrun --standalone --nproc-per-node=2 \
  examples/fusion_ops/matmul_reduce_scatter.py --force-recompile
```

Use `--help` for shape, layout, dtype, rank, core count and cache options.
Default dimensions `(M, N, K) = (2060, 2516, 166)` exercise tail tiles and
multiple communication rounds. The example compares the output shard with a
CPU reference. All ranks must allocate symmetric memory in the same order and
with identical sizes, and participating AIVs must execute matching barriers.
Torch owns the ACL lifecycle; SHMEM is finalized before the process group.

## QuantMatmul-AllToAll

`examples/fusion_ops/quant_matmul_alltoall.py` computes each rank's `A @ B`,
then sends the N-axis shard to its destination. Rank `r` receives one shard
from each source, in source rank order, as a BF16 tensor of shape
`(rank_size * M, N / rank_size)`. The sample verifies this layout against
a CPU reference using the decoded quantized inputs. MXFP8 E4M3, MXFP4 E2M1
and unquantized BF16 are available via `--format`.
QuantMatmul-AllToAll and Matmul-ReduceScatter use the same `TilingParams` in
`examples/common/params.py`. The quantized example sets `use_mx` and `group_size`.
The compute tiles match the C++ QuantMatmul-AllToAll example (M × N × K):

| Input | L1 tile | L0 tile |
| --- | --- | --- |
| MXFP8 | 128 × 256 × 256 | 128 × 256 × 128 |
| MXFP4 | 128 × 256 × 512 | 128 × 256 × 128 |
| BF16 | 128 × 256 × 256 | 128 × 256 × 64 |

The test shapes below give each peer whole 256-column tiles, matching the C++
MXFP8 and MXFP4 configurations. The DSL also supports a 128-column tail per peer.
An L1 K tile feeds successive L0 K slices (including the corresponding MX scales);
only the first slice initializes the accumulator.

The AIC writes its local shard directly to the output. Remote BF16 results
use two alternating TX stages laid out as `[stage, peer, row, shard column]`.
The AIC writes directly into each peer's contiguous window, which the AIV can send
as one PUT per peer per round when it fits the transport request limit. `--comm-interval` sets the number of M tiles
in each stage (default `clamp(ceil(M / 256), 1, 32)`); the kernel derives the
round height from the allocated TX shape. With single-node MTE (the default), each
paired AIV copies its AIC's tiles. With hierarchical transport, AICs produce peer windows in remote-group-first order. After FIX
writes its last tile for a peer, each contributing AIC increments that peer's local counter for
the current TX stage. Both AIV sub-blocks participate in peer assignment. Each peer has one
QP0 owner, which starts its UDMA or RDMA PUT as soon as its window is complete.
Before the AIC overwrites a TX stage, each owner drains its peer's QP0 and all local AIVs
release the stage together. At kernel exit, RDMA sends the epoch after the data on the
same ordered QP0. UDMA drains the data before sending the epoch. Each owner drains the
epoch PUT with `quiet(peer, params)`. One local AIV uses `wait_op(slot, CMP_GE, epoch)`
to observe every remote source. Data and epochs use `put_nbi` on the same QP. Input quantization scales stay local.

The example initializes SHMEM on the host through the native Python binding.
Before launching the kernel, all ranks share the results of their local UDMA
QP0 route checks.

Ranks must be node-major with equal ranks per node. A multi-node torchrun
infers the group size from `LOCAL_WORLD_SIZE`. On one node, set
`--group-size` to the number of local ranks to select UDMA. `N / rank_size`
and `K` must be multiples of 128. `M` can have a tail, and
`--comm-interval` selects the number of 128-row tiles in a window. It
defaults to `clamp(ceil(M / 256), 1, 32)`, the same round-height heuristic the
C++ example applies to `commInterval`, so large `M` keeps the round count at two.

For two ranks, source rank 0 computes both N shards. It writes its own shard
to rows `[0:M)` on rank 0 and sends the other shard to rows `[0:M)` on rank 1.
Source rank 1 fills rows `[M:2*M)` on both ranks in the same way.

```mermaid
flowchart LR
    A["AIC: MatMul of this round's rows"] --> L["Local N shard: write output directly"]
    A --> T["Remote N shards: write TX stage 0 or 1"]
    T --> F["MTE: FIX signals paired AIV"]
    T --> P["UDMA/RDMA: contributing AICs publish peer counter after FIX"]
    P --> V["QP owner sends ready peer window"]
    F --> V0["Paired AIV copies MTE tile"]
    V0 --> Y
    V0 --> Q
    V --> Y["Peer output: rows for this source rank"]
    V --> Q["Wait for store completion, then acknowledge TX stage"]
    Q -. "reuse the same stage two rounds later" .-> T
    Y --> B["MTE: device barrier. Hierarchical: wait for all remote Ready epochs."]
```

After rebuilding the DSL compiler and bitcode with the steps above:

```bash
cd python/tla_dist_dsl
python examples/fusion_ops/quant_matmul_alltoall.py --dump-tlair --rank-size 2
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 --force-recompile
```

For UDMA on two available local cards (set their physical IDs):

```bash
ASCEND_RT_VISIBLE_DEVICES="${DEVICES:?set DEVICES to two free cards}" \
  torchrun --standalone --nproc-per-node=2 examples/fusion_ops/quant_matmul_alltoall.py -- --group-size 2
```

For two 16-card nodes, use a SHMEM runtime and DSL bitcode built with the
target's Ascend950 RDMA backend and direct UDMA (relay disabled). Run the
following on **both** nodes from `python/tla_dist_dsl`. Set `MASTER_ADDR` to
a reachable address on node 0 and `NODE_RANK` to 0 or 1 on the respective
node. Expose the 16 local devices to each launcher in node-local rank order.
Multi-node runs initialize SHMEM in DEFAULT mode with the same TCP endpoint on every rank:
`tcp://MASTER_ADDR:8788`. Choose a free port reachable from both nodes with
`--shmem-port`; torchrun's `MASTER_PORT` is reserved for its own store.
Single-node runs use UNIQUEID unless an explicit SHMEM port is supplied.

```bash
torchrun --nnodes=2 --nproc-per-node=16 --node-rank="${NODE_RANK:?set 0 or 1}" \
  --master-addr="${MASTER_ADDR:?set node 0 address}" --master-port="${MASTER_PORT:-29500}" \
  examples/fusion_ops/quant_matmul_alltoall.py -- --group-size 16 --format mxfp8 \
  --m 769 --n 8192 --k 256 --comm-interval 2
```

### Bandwidth benchmark

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --benchmark --format mxfp8 \
  --warmup 5 --iterations 50 --m 512 --n 2048 --k 256
```

Add `--benchmark` to either launch. The benchmark reports a single summary on rank 0 after
all ranks pass the CPU reference check. It records NPU events on the kernel
stream around each launch, discards the warmup, and takes the maximum across
ranks for each measured iteration before computing the mean and p95. The
interval covers the fused Matmul, selected transfers and their device-side completion.
The inter-node kernel includes final Ready delivery and waits. An additional host rendezvous uses
Gloo after device synchronization, before any host reads the output. This
host rendezvous is outside the timed interval.
Compilation, warmup, the pre-launch host barrier, and CPU verification are
outside the reported interval. For short kernels, gaps between host submissions
on the stream can contribute to the measured interval.

`peer_bytes = M * (N / rank_size) * 2` counts the BF16 output sent to one
peer. `remote_bytes_per_rank = peer_bytes * (rank_size - 1)` counts only
remote sends, excluding the local shard and receive bytes.
`effective_GBps_per_rank = remote_bytes_per_rank / (fused_mean_us * 1000)`
is the effective per-rank AllToAll bandwidth over the fused operation, in
decimal GB/s.

Use `K=256` for all sizes. For 32 ranks, launch on both nodes with the
two-node command above and add `--benchmark --warmup 5 --iterations 50`.

| Per-peer payload | M (2 ranks) | N (2 ranks) | M (32 ranks) | N (32 ranks) |
| --- | ---: | ---: | ---: | ---: |
| 4 KiB | 8 | 512 | 8 | 8192 |
| 64 KiB | 128 | 512 | 128 | 8192 |
| 1 MiB | 512 | 2048 | 1024 | 16384 |
| 4 MiB | 1024 | 4096 | 2048 | 32768 |
| 8 MiB | 2048 | 4096 | 4096 | 32768 |

## Tests

With native MLIR Python bindings available:

```bash
python -m pip install -e '.[test]'
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pytest -q
cmake --build csrc/mlir/build --target check-tla-dist-lit
```

Pytest skips RDMA device linking when SHMEM has no active RDMA backend.
Lit checks both backends, event reservations and disabled-RDMA diagnostics
with the same compiler on any build host.

Pytest covers communication builders and parameters, compiler/launch ABI, bitcode
selection, SHMEM lifecycle and Matmul-ReduceScatter frontend IR, buffer geometry,
and argument validation. It checks typed wait calls and links UDMA GET/PUT and
signal/wait kernels for AIV and mixed AIC/AIV. Lit/FileCheck checks that
`tla_dist-lower-shmem-ptr-and-signal-or-wait` runs before `tla-lower-ptr`,
preserves the remote address and signal result, and diagnoses invalid signal/wait
operands. It also covers GET/PUT lowering, atomic-add reset, dynamic GM
normalization, operand/region diagnostics and the complete
example through the compiler pipeline. Native tests skip when `catlass._mlir.ir` is
unavailable; CPU-only results do not establish native compilation or NPU
correctness. Communication device correctness is covered by
[`tests/end_to_end`](tests/end_to_end/README.md), which runs real kernels on
two or more ranks on Ascend 950PR&950DT products:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  tests/end_to_end/test_remote_copy_mte.py
```

These tests cover MTE GET/PUT, GM↔UB routes, atomic ADD, padded/tail tiles,
dynamic descriptors, scratch reuse and device barrier visibility.
The [sync and signal suite](tests/end_to_end/README.md#device-sync-barrier-and-signalwait)
checks team and WORLD rendezvous and the values observed by two PEs using
`signal_op`, `signal_wait`, `wait_op` and `wait`.
Pytest collection excludes these standalone scripts. The MTE suite covers all supported routes;
atomic PUT requires P2P DMA_ADD support between the selected devices. The
distributed example additionally checks the fused Matmul-ReduceScatter result.

CI can build and run both suites from the repository root with
`bash .gitcode/scripts/pre_smoke.sh` and `pr_filelist.txt`. Set `ut_type=ir|lit|all`
to select suites, or `CI_DRY_RUN=1` to print commands without running them.
Pre-smoke builds against the repository's pinned SHMEM submodule, overriding
`TLA_DIST_DSL_SHMEM_ROOT` for this build, without configuring or building SHMEM.
If the DSL build fails, pre-smoke stops before running the dependent tests.


## Scalar and SIMT remote memory access

Use local views of **symmetric GM** for the remote operand. `pe` is the world PE
index. Passing an address already translated by `shmem_ptr` would translate it
a second time. Copies operate on contiguous linear rank-1 or rank-2 views with
matching dtypes and known logical extents. They copy the smaller element count
in physical address order, starting at each view's coordinate.

The Python API selects the MLIR op from the enclosing region. For example,
`put` emits `tla_dist.put` in the scalar body and `tla_dist.simt_put` in a
SIMT function. SIMT copy ops carry a `scope` of `thread`, `warp`, or `block`.

| Public calls on `tla_dist` | AIV scalar body | SIMT vector function |
|---|---|---|
| `p(dst, src, pe)`, `g(src, pe)` | Direct scalar access | Direct access per calling thread |
| `shmem_ptr(ptr, pe)` | Translate a directly mapped GM address | Translate a directly mapped GM address per thread |
| `put(dst, src, pe)`, `get(dst, src, pe)` | Blocking GM to GM, engine selected by ACLSHMEM | Thread MTE |
| `put_nbi`, `get_nbi` | Pass MTE, UDMA or RDMA `params` as the fourth argument. Omitting `params` or passing `None` is an error. | Thread MTE only. Omit `params` or pass `None`. Any other value is rejected. |
| `put_block`, `get_block`, `put_warp`, `get_warp` | Unavailable | Three arguments, group MTE |
| `put_nbi_block`, `get_nbi_block`, `put_nbi_warp`, `get_nbi_warp` | Unavailable | Required `params` selects MTE with `MTERemoteCopyParams()` or UDMA with `UDMARemoteCopyParams(qp_idx=...)` |
| `quiet_block(pe, params)`, `quiet_warp(pe, params)` | Unavailable | Wait on the matching UDMA queue and scope |

`p` converts its scalar to the destination dtype. `g` returns a scalar of the
source dtype. Both require single-element views. Ordinary blocking copies use
the PE's SHMEM transport configuration (SDMA, UDMA, MTE or RoCE). Keep its UB
staging range and event separate from live kernel scratch and events. The
pinned SHMEM runtime initially assigns MTE the first 16 KiB of UB and event 0.

If ACLSHMEM may select UDMA for the target PE, limit each AIV scalar blocking
`put` or `get` to **256 MiB** (67,108,864 FP32 elements). The DSL checks that
the element count fits in `uint32_t`. Neither the DSL nor ACLSHMEM v1.9.0
splits these UDMA transfers automatically. For larger copies, split both
views at the same element offsets and issue one call per chunk.

SIMT MTE supports local GM and UB. At return the source of a put can be reused
and the destination of a get can be read, including the NBI variants. For group
calls use identical arguments across the group. The pinned MTE warp backend
also executes a block-wide barrier, so every thread in the block must reach it.

SIMT UDMA requires Ascend 950 direct mode, GM operands, and 2 bytes to 256 MiB
per request. Configure the same `qp_num` on every host before SHMEM initialization.
Use `0 <= qp_idx < qp_num <= 56`. The DSL rejects constant indices outside
0–55. The device checks each index against the configured `qp_num`.
Use a distinct valid queue per concurrently driving group, including separate
queues for SIMD and SIMT. Only `qp_idx` may differ from the default params.
All threads must participate and each driving warp needs at least 16 active
lanes. Wait with the same PE, queue and scope before reusing the local buffer.
For a previously cached get destination, invalidate or bypass the data cache
before reading it. When an AIV scalar instruction consumes the result of a SIMT
function, synchronize VECTOR to SCALAR before the scalar load. The two-PE test
uses a VECTOR-to-SCALAR flag followed by `tla.arch.load_bypass_dcache`.
Remote consumption of a put needs separate PE synchronization.

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
    tla_dist.get_nbi_block(local_gm, symmetric_src, peer, params)
    tla_dist.quiet_block(peer, params)
```

The [two-PE remote access test](tests/end_to_end/test_simt_remote_access.py)
runs with `torchrun --standalone --nproc-per-node=2`. Select its transport with
`--engine mte` or `--engine udma`.
