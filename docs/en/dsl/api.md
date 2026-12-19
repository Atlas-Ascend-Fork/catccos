# Python DSL API reference

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [简体中文](../../zh/dsl/api.md)

Use these device APIs in an AIV kernel or on the AIV side of a MIX kernel on Ascend 950. Each API name links to its signature, parameter types, return value and constraints.

```python
from catccos import tla_dist
from catlass import tla
```

- **Context**　AIV scalar code runs inside `tla.vector()` and outside `tla.vec.func`. SIMT code runs in a nested `tla.vec.func(mode="simt", ...)`. A warp or block defines the cooperating group of threads.
- **Names**　Device functions are available from `tla_dist` and their respective submodules. See [`params`](rma.md#remotecopyparams) for copy parameters.
- **Indices**　`IndexLike` accepts a Python `int`, an integer `Numeric` or an MLIR integer or index value. `pe` is the WORLD rank of a SHMEM processing element (PE). `team` is a SHMEM team handle. Both are passed to the device as 32-bit integers.

[Quick start](quickstart.md) · [Host setup and compilation](host.md) · [Synchronization examples](synchronization.md) · [End-to-end tests](../../../python/tla_dist_dsl/tests/end_to_end/README.md)

On the host, use [`compile`](host.md#compile) to compile communication kernels and the [SHMEM Python API](host.md) to initialize communication and allocate symmetric memory.

## amo - Atomic operations

The `amo` module exports no standalone functions. Choose an entry below by the value you want to update.

| API | Purpose | Context |
| --- | --- | --- |
| [`signal_op`](direct.md#signal_op) | Pass [`SIGNAL_ADD`](amo.md#signal_add) to increment an Int32 signal on a PE. | AIV scalar |
| [`atomic_mode`](amo.md#atomic_mode) | Set the accumulation mode in `MTERemoteCopyParams` to add FP32 data to a GM destination with `get_nbi` or `put_nbi`. | AIV scalar · MTE |

## collective - Collective synchronization

| API | Purpose | Context |
| --- | --- | --- |
| [`sync`](collective.md#sync) | Wait for members of the selected team to reach the synchronization point. | AIV scalar |
| [`sync_all`](collective.md#sync_all) | Wait for all PEs in WORLD to reach the synchronization point. | AIV scalar |
| [`barrier`](collective.md#barrier) | Wait for completion on the selected backend, then synchronize members of the selected team. | AIV scalar |
| [`barrier_all`](collective.md#barrier_all) | Wait for completion on the selected backend, then synchronize all PEs in WORLD. | AIV scalar |

## direct - PE queries, queue completion and signals

| API | Purpose | Context |
| --- | --- | --- |
| [`my_pe`](direct.md#my_pe) | Query the calling PE’s rank in WORLD. | AIV scalar and SIMT |
| [`n_pes`](direct.md#n_pes) | Query the number of PEs in WORLD. | AIV scalar and SIMT |
| [`team_my_pe`](direct.md#team_my_pe) | Query the calling PE’s rank in the specified team. | AIV scalar and SIMT |
| [`team_n_pes`](direct.md#team_n_pes) | Query the number of PEs in the specified team. | AIV scalar and SIMT |
| [`has_credit`](direct.md#has_credit) | Check UDMA send queue capacity without waiting. | AIV scalar, SIMT |
| [`quiet`](direct.md#quiet) | Wait for outstanding requests to one PE on one UDMA or RDMA queue. | AIV scalar |
| [`quiet_warp`](direct.md#quiet_warp) | Wait for UDMA requests issued by a warp. | SIMT warp |
| [`quiet_block`](direct.md#quiet_block) | Wait for UDMA requests issued by a block. | SIMT block |
| [`signal_op`](direct.md#signal_op) | Update an Int32 signal word on a peer. | AIV scalar |
| [`signal_wait`](direct.md#signal_wait) | Wait for a local Int32 signal and return its observed value. | AIV scalar |
| [`wait_op`](direct.md#wait_op) | Wait until the first local element satisfies the comparison. | AIV scalar |
| [`wait`](direct.md#wait) | Wait until the first local element differs from the given value. | AIV scalar |
| [`SignalOp`](direct.md#signalop) | Overwrite a signal with `SIGNAL_SET` or increment it with `SIGNAL_ADD`. | Enum |
| [`ComparisonType`](direct.md#comparisontype) | Choose `CMP_EQ`, `CMP_NE`, `CMP_GT`, `CMP_GE`, `CMP_LT` or `CMP_LE`. | Enum |

## mem - Symmetric address translation

| API | Purpose | Context |
| --- | --- | --- |
| [`shmem_ptr`](mem.md#shmem_ptr) | Translate a symmetric GM pointer to the corresponding address on a PE. | AIV scalar and SIMT |

## rma - One-sided remote memory access

| API | Purpose | Context |
| --- | --- | --- |
| [`p`](rma.md#p) | Write a scalar directly to a PE. | AIV scalar and SIMT |
| [`g`](rma.md#g) | Read a scalar directly from a PE. | AIV scalar and SIMT |
| [`put`](rma.md#put) | Write a contiguous range to a peer with a blocking call. | AIV scalar and SIMT |
| [`get`](rma.md#get) | Read a contiguous range from a peer with a blocking call. | AIV scalar and SIMT |
| [`put_nbi`](rma.md#put_nbi) | Issue a nonblocking write. Pass `params` in the AIV scalar body and omit it in a SIMT thread. | AIV scalar and SIMT |
| [`get_nbi`](rma.md#get_nbi) | Issue a nonblocking read. Pass `params` in the AIV scalar body and omit it in a SIMT thread. | AIV scalar and SIMT |
| [`put_warp`](rma.md#put_warp) | Threads in a warp perform a blocking MTE write to a peer. | SIMT warp |
| [`get_warp`](rma.md#get_warp) | Threads in a warp perform a blocking MTE read from a peer. | SIMT warp |
| [`put_block`](rma.md#put_block) | Threads in a block perform a blocking MTE write to a peer. | SIMT block |
| [`get_block`](rma.md#get_block) | Threads in a block perform a blocking MTE read from a peer. | SIMT block |
| [`put_nbi_warp`](rma.md#put_nbi_warp) | Threads in a warp issue a nonblocking MTE or UDMA write to a peer. | SIMT warp |
| [`get_nbi_warp`](rma.md#get_nbi_warp) | Threads in a warp issue a nonblocking MTE or UDMA read from a peer. | SIMT warp |
| [`put_nbi_block`](rma.md#put_nbi_block) | Threads in a block issue a nonblocking MTE or UDMA write to a peer. | SIMT block |
| [`get_nbi_block`](rma.md#get_nbi_block) | Threads in a block issue a nonblocking MTE or UDMA read from a peer. | SIMT block |
| [`RemoteCopyParams`](rma.md#remotecopyparams) | Base type for transport-specific copy parameters. | Parameter type |
| [`MTERemoteCopyParams`](rma.md#mteremotecopyparams) | Configure MTE staging, events and write mode. | AIV scalar and SIMT groups |
| [`UDMARemoteCopyParams`](rma.md#udmaremotecopyparams) | Select a UDMA queue for GM-to-GM transfers. | AIV scalar and SIMT groups |
| [`params.Action`](rma.md#action) | Choose when to submit direct UDMA requests. | AIV scalar |
| [`params.UDMAOpConfig`](rma.md#udmaopconfig) | Configure UDMA ordering and the fence bit. | AIV scalar |
| [`params.SubmitState`](rma.md#submitstate) | Share device state across a UDMA submission group. | AIV scalar |
| [`RDMARemoteCopyParams`](rma.md#rdmaremotecopyparams) | Select an RDMA queue for GM-to-GM transfers. | AIV scalar |
