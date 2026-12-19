# rma - One-sided remote memory access

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [`rma.py`](../../../python/tla_dist_dsl/catccos/tla_dist/rma.py) · [简体中文](../../zh/dsl/rma.md)

`put` writes a local source to a peer. `get` reads from a peer into a local destination. Both take the destination first. Supply a local symmetric GM view for the remote operand. The API resolves its peer address using `pe`.

| Context | Local memory | Transport | Completion |
| --- | --- | --- | --- |
| AIV scalar `put` / `get` | GM | SHMEM selects a backend per PE | Blocking return |
| AIV scalar `put_nbi` / `get_nbi` | GM, also UB with MTE | Pass [copy parameters](#remotecopyparams) | Pipeline events for MTE, [`quiet`](direct.md#quiet) for UDMA and RDMA |
| SIMT thread | GM or UB | MTE. For NBI, omit `params` or pass `None`. | Reuse the PUT source or read the GET destination on return |
| SIMT warp / block | GM or UB for MTE, GM for UDMA | Blocking calls use MTE. NBI requires MTE or UDMA parameters. | Same MTE rule. For UDMA use the matching [`quiet_warp`](direct.md#quiet_warp) or [`quiet_block`](direct.md#quiet_block). |

The enclosing region selects the IR operation. For example, `put` emits `tla_dist.put` in the AIV scalar body and `tla_dist.simt_put` in SIMT. SIMT copies use a `scope` of `thread`, `warp` or `block`.

## Views and types

- `p` and `g` take single-element views. `put`, `get` and all SIMT copies require contiguous rank-1 or rank-2 views with known logical extents. Source and destination must have the same dtype. Copy the smaller element count in physical address order starting at each view’s coordinate, up to `UINT32_MAX` elements.
- Scalar reads and writes and linear copies accept `Float16`, `BFloat16`, `Float32`, `Int8`, `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`, `UInt32` and `UInt64` elements. `Char` aliases `tla.Int8`.
- AIV scalar `put_nbi` and `get_nbi` operate on 2D tiles and also accept `Float64`. Use matching dtypes and row-major views with a column stride of 1. Row padding and dynamic row strides are supported. Take the smaller extent of the two views on each axis. Ordinary copies preserve the bit pattern.

Device functions accept the keyword-only argument `loc` of type `mlir_ir.Location | None`. It defaults to `None`. Omit it unless you need to supply a source location for MLIR.

## `p`

Write a scalar directly to a PE.

```text
p(
    dst: Tensor,
    src: Numeric | float,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Single-element symmetric GM view on the peer. |
| `src` | `Numeric \| float` | Scalar converted to the element type of `dst`. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

Requires a direct mapping. In SIMT each calling thread performs a store.

```python
tla_dist.p(dst, 1, peer)
```

## `g`

Read a scalar directly from a PE.

```text
g(src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> Numeric
```

| Parameter | Type | Description |
| --- | --- | --- |
| `src` | `Tensor` | Single-element symmetric GM view on the peer. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

**Returns** A `Numeric` of the element type of `src`.

Requires a direct mapping. In SIMT each calling thread performs a load.

```python
value = tla_dist.g(src, peer)
```

## `put`

Write a contiguous range to a peer with a blocking call.

```text
put(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Symmetric GM view on the destination PE. |
| `src` | `Tensor` | Local source view. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

In the AIV scalar body, use GM-to-GM views. SHMEM selects SDMA, UDMA, MTE or RoCE. Reserve the first 16 KiB of UB and event 0 for the default MTE configuration. If UDMA is possible, limit each call to 256 MiB and split larger views manually at matching element offsets. SIMT threads use MTE with local GM or UB.

```python
tla_dist.put(dst, src, peer)
```

## `get`

Read a contiguous range from a peer with a blocking call.

```text
get(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Local destination view. |
| `src` | `Tensor` | Symmetric GM view on the source PE. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

In the AIV scalar body, use GM-to-GM views. SHMEM selects SDMA, UDMA, MTE or RoCE. Reserve the first 16 KiB of UB and event 0 for the default MTE configuration. If UDMA is possible, limit each call to 256 MiB and split larger views manually at matching element offsets. SIMT threads use MTE with local GM or UB.

```python
tla_dist.get(dst, src, peer)
```

## `put_nbi`

Issue a nonblocking write to a peer.

```text
put_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Symmetric GM view on the destination PE. |
| `src` | `Tensor` | Local source view. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `RemoteCopyParams \| None` | In the AIV scalar body pass [MTE](#mteremotecopyparams), [UDMA](#udmaremotecopyparams) or [RDMA](#rdmaremotecopyparams) parameters. In a SIMT thread omit this argument or pass `None`. |

The AIV scalar body supports GM-to-GM copies. MTE also supports UB-to-GM copies. Network copies split at the request limit. Call [`quiet`](direct.md#quiet) per PE and QP before buffer reuse. SIMT threads use contiguous views and MTE.

Coordinate [remote readiness](synchronization.md#signal_op) before the peer consumes the data.

```python
params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0, ub_workspace=scratch, event_id=0)
tla_dist.put_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
```

## `get_nbi`

Issue a nonblocking read from a peer.

```text
get_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Local destination view. |
| `src` | `Tensor` | Symmetric GM view on the source PE. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `RemoteCopyParams \| None` | In the AIV scalar body pass [MTE](#mteremotecopyparams), [UDMA](#udmaremotecopyparams) or [RDMA](#rdmaremotecopyparams) parameters. In a SIMT thread omit this argument or pass `None`. |

The AIV scalar body supports GM-to-GM copies. MTE also supports GM-to-UB copies. Network copies split at the request limit. Call [`quiet`](direct.md#quiet) per PE and QP before buffer reuse. SIMT threads use contiguous views and MTE.

```python
params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0, ub_workspace=scratch, event_id=0)
tla_dist.get_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
```

## `put_warp`

Threads in a warp perform a blocking MTE write to a peer.

```text
put_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Symmetric GM view on the destination PE. |
| `src` | `Tensor` | Local source view. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

Use identical arguments within each warp. MTE supports local GM and UB. The MTE warp implementation includes a block barrier. Every thread in the block must reach this call.

```python
tla_dist.put_warp(dst, src, peer)
```

## `get_warp`

Threads in a warp perform a blocking MTE read from a peer.

```text
get_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Local destination view. |
| `src` | `Tensor` | Symmetric GM view on the source PE. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

Use identical arguments within each warp. MTE supports local GM and UB. The MTE warp implementation includes a block barrier. Every thread in the block must reach this call.

```python
tla_dist.get_warp(dst, src, peer)
```

## `put_block`

Threads in a block perform a blocking MTE write to a peer.

```text
put_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Symmetric GM view on the destination PE. |
| `src` | `Tensor` | Local source view. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

Use identical arguments within each block. MTE supports local GM and UB. Every thread in the block must participate.

```python
tla_dist.put_block(dst, src, peer)
```

## `get_block`

Threads in a block perform a blocking MTE read from a peer.

```text
get_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Local destination view. |
| `src` | `Tensor` | Symmetric GM view on the source PE. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

Use identical arguments within each block. MTE supports local GM and UB. Every thread in the block must participate.

```python
tla_dist.get_block(dst, src, peer)
```

## `put_nbi_warp`

Threads in a warp issue a nonblocking MTE or UDMA write to a peer.

```text
put_nbi_warp(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Symmetric GM view on the destination PE. |
| `src` | `Tensor` | Local source view. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | Required. Use default MTE parameters or set only `qp_idx` for UDMA. |

Use identical arguments within each warp. MTE supports local GM and UB. The MTE warp implementation includes a block barrier. Every thread in the block must reach this call.

[UDMA](#udmaremotecopyparams) requires GM-to-GM views and 2 B to 256 MiB per call. Call [`quiet_warp`](direct.md#quiet_warp) with the same PE and QP before reusing local storage.

```python
tla_dist.put_nbi_warp(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `get_nbi_warp`

Threads in a warp issue a nonblocking MTE or UDMA read from a peer.

```text
get_nbi_warp(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Local destination view. |
| `src` | `Tensor` | Symmetric GM view on the source PE. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | Required. Use default MTE parameters or set only `qp_idx` for UDMA. |

Use identical arguments within each warp. MTE supports local GM and UB. The MTE warp implementation includes a block barrier. Every thread in the block must reach this call.

[UDMA](#udmaremotecopyparams) requires GM-to-GM views and 2 B to 256 MiB per call. Call [`quiet_warp`](direct.md#quiet_warp) with the same PE and QP before reusing local storage.

```python
tla_dist.get_nbi_warp(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `put_nbi_block`

Threads in a block issue a nonblocking MTE or UDMA write to a peer.

```text
put_nbi_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Symmetric GM view on the destination PE. |
| `src` | `Tensor` | Local source view. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | Required. Use default MTE parameters or set only `qp_idx` for UDMA. |

Use identical arguments within each block. MTE supports local GM and UB. Every thread in the block must participate.

[UDMA](#udmaremotecopyparams) requires GM-to-GM views and 2 B to 256 MiB per call. Call [`quiet_block`](direct.md#quiet_block) with the same PE and QP before reusing local storage.

```python
tla_dist.put_nbi_block(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `get_nbi_block`

Threads in a block issue a nonblocking MTE or UDMA read from a peer.

```text
get_nbi_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `dst` | `Tensor` | Local destination view. |
| `src` | `Tensor` | Symmetric GM view on the source PE. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | Required. Use default MTE parameters or set only `qp_idx` for UDMA. |

Use identical arguments within each block. MTE supports local GM and UB. Every thread in the block must participate.

[UDMA](#udmaremotecopyparams) requires GM-to-GM views and 2 B to 256 MiB per call. Call [`quiet_block`](direct.md#quiet_block) with the same PE and QP before reusing local storage.

```python
tla_dist.get_nbi_block(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `RemoteCopyParams`

`RemoteCopyParams` is the base class for the parameters of `get_nbi` and `put_nbi`.

Choose [MTE](#mteremotecopyparams), [UDMA](#udmaremotecopyparams) or [RDMA](#rdmaremotecopyparams) from [`params`](../../../python/tla_dist_dsl/catccos/tla_dist/params.py). Fields appear in constructor order.

## `MTERemoteCopyParams`

Configure MTE staging, events and write mode.

| Parameter | Type | Description |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | Defaults to `NONE`. See the [atomic add constraints](amo.md#atomic_mode) for `ADD`. |
| `compact` | `bool` | Defaults to `False`. Set to `True` only for a tightly packed UB-to-GM PUT. |
| `ub_workspace` | `Tensor \| None` | Defaults to `None`. Use the payload dtype and pad each UB row to a multiple of 32 B. |
| `event_id` | `int \| None` | Defaults to `None`. Supply a compile-time integer from 0 to 7 when required. |

For AIV scalar GM-to-GM copies set both `ub_workspace` and `event_id`. Omit both for GM-to-UB GET and UB-to-GM PUT. SIMT groups require the default `MTERemoteCopyParams()`.

## `UDMARemoteCopyParams`

Select a UDMA queue for GM-to-GM transfers. In the AIV scalar body, supply both `ub_workspace` and `event_id`.

```text
params.UDMARemoteCopyParams(
    atomic_mode=tla.params.AtomicMode.NONE, qp_idx=0, ub_workspace=None, event_id=None,
    *, action=params.Action.IMMEDIATE, submit_state=None, op_config=params.UDMAOpConfig(),
)
```

| Parameter | Type | Description |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | Only the default `NONE` is supported. |
| `qp_idx` | `IndexLike` | Queue index, default 0. Use a nonnegative index below the configured QP count. |
| `ub_workspace` | `Tensor \| None` | Defaults to `None`. Align the control scratch address to 32 bytes. |
| `event_id` | `int \| None` | Defaults to `None`. Supply a compile-time integer from 0 to 7 when required. |
| `action` | [`params.Action`](#action) | Keyword-only. Defaults to `IMMEDIATE`. Pass an enum member. |
| `submit_state` | [`params.SubmitState`](#submitstate) \| `None` | Keyword-only. Use `None` for `IMMEDIATE` and the same device state for `DEFER` and `SUBMIT` in a group. |

### `UDMAOpConfig`

The keyword-only `op_config` takes an immutable `params.UDMAOpConfig(order=params.UDMAOrder.NO, fence=False)`. SIMT only accepts the default.
On one PE/QP, SO waits for preceding RO/SO requests, not NO, other queues or MTE stores. Write data with `params.UDMAOrder.RO` and then a ready flag with `params.UDMAOrder.SO`.
`fence` sets the WQE fence bit, not a replacement for `quiet`. IMMEDIATE requests a CQE per WQE, DEFER requests none and SUBMIT requests one on the last WQE only.

### `Action`

Direct UDMA supports three actions for [`put_nbi`](#put_nbi) and [`get_nbi`](#get_nbi) in the AIV scalar body.

- `IMMEDIATE` submits each request as it is built, using 256 B of UB.
- `DEFER` stages all segments of the tile in UB. Empty tiles have no effect.
- `SUBMIT` adds a nonempty tile, submits the group on its last segment and resets the state for reuse.

An empty `SUBMIT` has no effect. If you omit a nonempty `SUBMIT`, the deferred requests remain unpublished even at `quiet` or scope exit.

The caller must provide a valid remote PE, QP and enough contiguous UB for the whole group. Reserve 64 B per work queue entry (WQE), including the final tile. Count each physical request after row splitting and 256 MiB chunking. Keep the total below the send queue depth. The DSL does not check group capacity or submit automatically.

### `SubmitState`

Create `params.SubmitState()` inside `tla.vector()`. The example groups two PUTs. For GETs, use `rma.get_nbi` at both call sites.

```python
from catccos.tla_dist import direct, params, rma
from catlass import tla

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

- Keep the direction, PE, QP, event and contiguous 32-byte aligned UB workspace fixed until `SUBMIT` returns. Reserve the workspace exclusively. Concurrent groups need distinct queues, states, events and disjoint workspaces. The caller must prevent conflicts.
- In a device loop, choose between fixed parameter objects and submit the last nonempty tile. Finish the group before blocking GET/PUT, an automatic barrier that can wait on QP 0, or scope exit.
- Call [`quiet`](direct.md#quiet) after submission before reading GET results or reusing PUT sources.

### SIMT groups

SIMT groups on Ascend 950 require direct mode. Set only `qp_idx`. Configure the same `qp_num` on each host before SHMEM initialization, with `0 <= qp_idx < qp_num <= 56`. Give concurrent groups driving the same PE distinct queues, including separate queues for SIMD and SIMT. All threads must participate and each driving warp needs at least 16 active lanes.

The [two-PE SIMT test](../../../python/tla_dist_dsl/tests/end_to_end/test_simt_remote_access.py) illustrates this pattern.

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
    tla_dist.get_nbi_block(local_gm, symmetric_src, peer, params)
    tla_dist.quiet_block(peer, params)
```

Invalidate or bypass the data cache before reading a cached GET destination. For a scalar load after SIMT, synchronize VECTOR to SCALAR first, then use `tla.arch.load_bypass_dcache`. Coordinate remote consumption of PUT data separately.

## `RDMARemoteCopyParams`

Select an RDMA queue for GM-to-GM transfers.

| Parameter | Type | Description |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | Only the default `NONE` is supported. |
| `qp_idx` | `IndexLike` | Queue index, default 0. Use a nonnegative index below the configured QP count. |
| `ub_workspace` | `Tensor \| None` | Defaults to `None`. Align the control scratch address to 32 bytes. |
| `event_id` | `int \| None` | Defaults to `None`. Supply a compile-time integer from 0 to 7 when required. |

[Check the RDMA backend](build.md) selected by SHMEM at runtime. Both submission and [`quiet`](direct.md#quiet) require 128 B of UB and an event. Use the same PE, QP and backend.

## UB workspace and events for AIV scalar NBI

| Operation | UB workspace | Reserved event directions |
| --- | --- | --- |
| MTE GM→GM | Payload dtype, each row rounded up to 32 B | MTE2→MTE3 |
| MTE GM↔UB | None | — |
| RDMA GM→GM / quiet (XSCALE) | 128 B | SCALAR→MTE3, MTE3→SCALAR |
| RDMA GM→GM / quiet (HNS_1825) | 128 B | SCALAR→MTE3, MTE3→SCALAR, MTE2→SCALAR |
| UDMA GM→GM | 256 B for `IMMEDIATE`, 64 B per WQE for explicit groups | SCALAR→MTE3, MTE3→SCALAR |
| UDMA quiet | None | — |

Pass both workspace and a compile-time `event_id` (0–7) for GM→GM and RDMA quiet. Network control workspaces can use UInt8. Provide 32-byte alignment and enough contiguous capacity. Omit both arguments for MTE GM↔UB. Automatic flags skip reserved IDs per pipe direction. Avoid collisions when assigning flags explicitly.

MTE GM→GM synchronizes its internal MTE2→MTE3 staging edge. An 8×13 FP32 tile needs at least 8×16×4 = 512 B of scratch. Wait for the previous MTE3 store before reusing a slot. Assign distinct events to ping-pong slots. Here `scratch` is an allocated UB tensor of the payload dtype.

```python
copy_done = tla.flag("copy_done", tla.pipes.MTE3, tla.pipes.MTE2)
with tla.vector():
    params = tla_dist.params.MTERemoteCopyParams(ub_workspace=scratch, event_id=0)
    tla_dist.get_nbi(dst, src, pe, params)
    tla.set_flag(copy_done)
    tla.wait_flag(copy_done)
```

## Network request limits for AIV scalar NBI

Large contiguous transfers are split into requests of at most `UINT32_MAX / sizeof(T)` whole elements for RDMA or 256 MiB for UDMA. When both row strides equal the copy width, the backend merges all rows before splitting. Otherwise it splits each row separately. Use `quiet` to wait for all submitted chunks on that QP.

[Wait for completion and notify a receiver](synchronization.md#quiet) · [Parameter definitions](../../../python/tla_dist_dsl/catccos/tla_dist/params.py) · [Hierarchical copy example](../../../python/tla_dist_dsl/examples/common/comm/tile/remote_copy.py)
