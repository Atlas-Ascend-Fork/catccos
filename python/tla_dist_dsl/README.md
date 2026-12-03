# CATCCOS TLA_DIST DSL

The Matmul-ReduceScatter example supports Ascend 950PR&950DT products:
`examples/fusion_ops/matmul_reduce_scatter.py`. For rank `r`, its output is
`sum(A_p @ B_p for p in ranks)[r * (M / world_size):(r + 1) * (M / world_size), :]`.
Inputs use matching FP16 or BF16 dtypes and row-major or column-major layouts;
output and communication use FP32. M must be divisible by the rank count.

The [DeepEP MegaMoE example](examples/mega_moe/README.md) fuses routing,
SHMEM dispatch, A8W4 GMM1 and GMM2, BF16 SwiGLU, MXFP8 quantization, and
weighted Unpermute into a single MIX kernel launch.

Compute operations and types come from the pinned `catlass.tla` package.
CATCCOS owns the `tla_dist` MLIR dialect, communication lowering, SHMEM device
bitcode, compiler/launch adapter, and SHMEM host lifecycle.

The device functions are available in operation modules and directly at package level.

- `rma.remote_copy(dst, src, params=None, *, peer, ub_tensor=None, event_id=None)`:
  asynchronously copy matching RowMajor tensors. MTE supports BF16, FP32, Int32 and UInt32. GET resolves `src` on
  the peer; PUT resolves `dst` on the peer. Source and destination column
  strides must be provably 1; row padding, dynamic shapes and dynamic row
  strides are supported. Dynamic column strides that cannot be proven to be
  1 are rejected during device lowering. MTE supports GM→GM and GM↔UB;
  GM→GM requires an explicit `CopyParams(mode="get")` or `CopyParams(mode="put")`.
  For GM↔UB, `mode` may be omitted (`None`): GM→UB selects GET and UB→GM
  selects PUT. Explicit GET/PUT values that conflict with a GM↔UB route raise
  an error. Atomic ADD requires FP32, MTE, and a GM destination.
  `compact=True` selects byte-packed UB rows for MTE UB→GM PUT and cannot
  be combined with atomic ADD.
  `CopyParams` adds `mode`, `transport`, `atomic_mode`, `compact`, the UDMA-only
  `wqe_pipe`, and `qp_idx` to upstream compute parameters. `qp_idx` defaults
  to 0 and selects the RDMA/UDMA queue. It accepts a constant or runtime DSL
  integer; MTE ignores it.
- `collective.sync_all(transport=SyncTransport.AUTO)`: WORLD arrival of all actual AIVs;
  it does not complete outstanding NBI requests.
- `collective.barrier_all(transport=SyncTransport.AUTO)`: complete each AIV's local work
  and SHMEM's default device communication domain, then synchronize WORLD.
  Nondefault QP work still requires the matching explicit `quiet`.
- `direct.signal(flag, value, *, peer, op=SignalOp.SET)`: publish an Int32 value to the
  peer's symmetric GM slot using MTE SET or ADD. It does not complete earlier
  payload transfers. Independent SET writers need separate cache lines; SET
  does not promise atomic publication by multiple writers to one slot.
- `direct.wait_until(counter, value, *, cmp=CompareOp.EQ)`: wait on the local GM slot,
  returning `None`. The supported types are Float32 and Int/UInt8/16/32/64.
  Dynamic thresholds must match the counter dtype; integer literals are range
  checked. Float32 excludes NaN and finite values that overflow Float32.
  The wait refreshes its counter only, without acquiring other payload lines.
- `direct.quiet(params, *, peer, ub_tensor=None, event_id=None)`: wait for earlier
  RDMA/UDMA GET/PUT requests to the peer on `params.transport` and
  `params.qp_idx`. `params` must be a `CopyParams` object; only these two
  fields are used. `mode`, `atomic_mode`, and `wqe_pipe` do not affect the wait.
  RDMA requires UB scratch and a compile-time integer `event_id`; UDMA accepts neither.
- `mem.shmem_ptr(ptr, peer)`: translate a pointer into the local SHMEM symmetric
  device heap to the corresponding GM pointer on a world PE. The result
  retains the input pointer's pointee dtype and declared byte alignment, and
  can back a tensor view.
  To write one Int32 to a peer while bypassing DCache, use
  `tla.arch.store_bypass_dcache(tla_dist.shmem_ptr(dst, peer), value)`.
  The translated address must be 4-byte aligned after any pointer arithmetic.
  Call `shmem_ptr` in the scalar body of `tla.vector()` with a directly
  accessible peer mapping and arrange synchronization for subsequent accesses.

Synchronization uses ordinary `SyncTransport`, `SignalOp`, `CompareOp` Enum
members only; CopyParams keeps its separate string compatibility. SDMA is reserved.
AUTO calls standard SHMEM on single-side MIX_AIV_1_0; explicit MTE uses vector
sync, RDMA uses public ROCE, and UDMA uses uint64 SET/GE dissemination. Explicit
routes never fall back or alter topology. MTE barrier completes local AIV work;
RDMA barrier drains configured QPs; UDMA barrier drains default-QP/shared-jetty
work. Nondefault UDMA queues require matching quiet. All WORLD PEs/AIVs enter in
the same order; loops must be locally uniform. Explicit routes support real MIX
AIV sides independently of AIC completion. Actual core ratios determine resident
block limits; hardware AIV rendezvous requires batch scheduling.

Signal/wait require linear symmetric GM slots `(1,)` or `(1,1)` and independent
cacheline ownership. Wait refreshes its counter, not unrelated payload. Callers
must explicitly complete/acquire payload before publication/consumption. Signal
SET prefers MTE or owner-only ROCE; ADD requires MTE. The pinned read-only topology
adapter rejects incompatible state/header versions. AUTO/RDMA/SET reserve
S→MTE3/MTE3→S event0 (HNS also MTE2→S); ADD reserves S→MTE3 event0.
These operations leave188KiB user UB; runtime scratch is192KiB/16KiB/event0.

`ShmemRuntime` allocates an aligned independent arena before user allocations.
Persistent uint64 epochs may reach MAX but never wrap. A hidden i64 tail resolves
the live arena at every launch, including fresh/disk/memory cache paths; user
argument packing is unchanged. Ownership, context/instance, bounds and registration
are checked. Loaded collective handles cannot cross ACL contexts. Finish related
async work before finalize; there is no implicit per-launch Host wait. RDMA and
cross-server device execution remain user-deferred. See
[the runnable four-API sample](examples/comm/synchronization.py) and
[standalone tests](tests/end_to_end/README.md).

## Dependencies and build

From the CATCCOS repository root, initialize the pinned sources:

```bash
git submodule update --init 3rdparty/catlass 3rdparty/shmem
git -C 3rdparty/catlass submodule update --init --recursive python/tla_dsl/3rdparty/AscendNPU-IR
```

Use the Catlass and SHMEM revisions pinned by this repository, and the
AscendNPU-IR revision pinned by Catlass. Any prebuilt AscendNPU-IR
installation must match that pinned revision.

SHMEM device headers, Python package and runtime library must use the same
revision; build/install the pinned SHMEM package using its own instructions.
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
`ascend-catlass`. From `python/tla_dist_dsl`, with the CANN environment activated:

```bash
python -m pip install "pybind11==2.13.6"
export ASCEND_HOME_PATH=/path/to/cann
export BISHENG_COMPILER_PATH=/path/to/bisheng/bin
bash build.sh
python -m pip install -e .
```

CATCCOS reads RDMA settings from the selected SHMEM source tree. The default
is `3rdparty/shmem`; select a third-party SHMEM tree with:

```bash
TLA_DIST_DSL_SHMEM_ROOT=/path/to/shmem bash build.sh
```

The selected tree must contain the device sources. If `build/CMakeCache.txt`
or `build/compile_commands.json` is missing, CATCCOS prints the missing path
and builds with RDMA disabled; MTE and UDMA remain available. UDMA helpers
are compiled with relay disabled and require a matching SHMEM build at runtime.
To enable RDMA, build SHMEM first and use its matching Host library and Python
package at runtime.
CATCCOS reads `ACLSHMEM_RDMA_SUPPORT`, `SOC_TYPE`, and `ACLSHMEM_RDMA_BACKEND`
from the cache and checks the device compilation definitions against them.
With RDMA enabled, the supported configurations are Ascend950 with XSCALE or
HNS_1825. HNS_1825's effective `ACLSHMEMI_HNS_1825_PI_ON_CHIP=0` or `=1`
is also read from the device commands and applied to both AIV and mixed-AIV
helpers. Invalid or inconsistent configuration causes a configuration error.

When SHMEM has `ACLSHMEM_RDMA_SUPPORT=OFF`, CATCCOS omits RDMA GET/PUT and
quiet helpers. Lowering these operations reports `RDMA is not enabled in this
build`. CMake tracks both SHMEM configuration files and reruns configuration
when they change. `TLA_DIST_RDMA_BACKEND` is an internal detected value.

`build.sh` selects pybind11 from the active Python package for both CMake
builds, avoiding a conflicting Conda prefix installation. It first
builds/installs Catlass's bundled `catlass._mlir` and `_tla_type_bridge_native.so`, then
builds `TlaDistCompile` and the communication bitcode. Compute templates are
generated with the pinned Catlass's `bc_compile` helpers during the CMake build. CATCCOS does not load a
second native MLIR bridge into Python; it exchanges MLIR text with the compiler
subprocess. The extension uses private interfaces of the pinned Catlass DSL.

Install the SHMEM Python package from the current submodule.
`ShmemRuntime(transport="rdma"/"udma", qp_num=1)` converts UID bytes with
`UniqueId.from_bytes()` and creates an `InitAttr`. It calls the public Python
bindings `aclshmemx_set_attr_uniqueid_args` and `aclshmemx_set_qp_num`, then
sets `option_attr.data_op_engine_type` and calls `aclshmemx_init_attr`.
The default MTE path keeps SHMEM's four-argument Python UID initializer and
ignores `qp_num`. Host and stream barriers also use SHMEM's public Python
bindings. For RDMA/UDMA, all ranks must use the same QP count, and kernels
must keep `0 <= qp_idx < qp_num`. Each `(peer, qp_idx)` is submitted and waited
on sequentially by one AIV. UDMA QP APIs require `ACLSHMEM_RELAY_SUPPORT=OFF`;
the build checks the available SHMEM configuration for this requirement.
Older installed wheels must be replaced when updating the submodule.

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

The build packages normal and icache templates for AIC, AIV, and mixed AIV.
`TlaDistCompile` reports which cores issue `tla.arch.icache_prefetch`
after lowering. The Python compiler selects the icache template for each
issuing core. A core that only queries prefetch status uses the normal template.
The mixed AIV template uses
`-D__CCE_AICORE_ENABLE_MIX__=1` to select SHMEM hardware synchronization through
`AscendC::SyncAll<true>()` while retaining ordinary AIV code generation and
plain C ABI exports. The final HIVMC invocation performs mixed-kernel code
generation. Rebuild after changing device functions; `--force-recompile` only
recompiles the example kernel.

The root CMake build also supports `-DCATCCOS_ENABLE_TLA_DIST_DSL=ON` and target
`tla_dist-compiler`. CMake accepts `CATLASS_TLA_DSL_ROOT` and
`TLA_DIST_DSL_SHMEM_ROOT` for compatible external source trees. `build.sh` uses
the pinned Catlass submodule. A shared `CATLASS_DSL_PREBUILT_ASCENDNPU_IR`
override is available for a matching external build and forwarded to Catlass's source/install settings; these can also be
set individually with `CATLASS_DSL_ASCENDNPU_IR_ROOT` and
`CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`. Set `TLA_DIST_DSL_COMPILE` for an external compiler
executable or `TLA_DIST_DSL_BASE_BITCODE` for custom templates matching the kernel
mode. The nested editable install defaults to `PIP_NO_BUILD_ISOLATION=false`.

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

## Tests

With native MLIR Python bindings available:

```bash
python -m pip install -e '.[test]'
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pytest -q
cmake --build csrc/mlir/build --target check-tla-dist-lit
```

Pytest automatically skips RDMA kernel compilation and linking tests when the
build disables RDMA; they run when the selected SHMEM build enables XSCALE or
HNS_1825. The tests read `TlaDistCompile.json` beside the selected compiler,
which CMake generates and packages with the executable. Frontend validation
and build script tests run regardless of the selected backend.
Lit also selects tests using the build configuration: an RDMA-disabled build checks
that RDMA GET, PUT, and quiet fail with `RDMA is not enabled in this build`;
an RDMA-enabled build runs the RDMA lowering tests instead. UDMA lowering,
flag reservation, and diagnostic tests run in both configurations.

Pytest covers communication builders and parameters, compiler/launch ABI, bitcode
selection, SHMEM lifecycle and Matmul-ReduceScatter frontend IR, buffer geometry,
and argument validation. Lit/FileCheck covers remote-copy lowering, atomic-add
reset, dynamic GM normalization, operand/region diagnostics and the complete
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
Pytest collection excludes these standalone scripts. All 27 MTE cases run;
atomic PUT requires P2P DMA_ADD support between the selected devices. The
distributed example additionally checks the fused Matmul-ReduceScatter result.

CI can build and run both suites from the repository root with
`bash .gitcode/scripts/pre_smoke.sh` and `pr_filelist.txt`. Set `ut_type=ir|lit|all`
to select suites, or `CI_DRY_RUN=1` to print commands without running them.
Pre-smoke builds against the repository's pinned SHMEM submodule, overriding
`TLA_DIST_DSL_SHMEM_ROOT` for this build, without configuring or building SHMEM.
Missing SHMEM configuration files disable RDMA in the DSL build. If the DSL
build fails, pre-smoke stops before running the dependent tests.
