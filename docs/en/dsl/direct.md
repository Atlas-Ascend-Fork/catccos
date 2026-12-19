# direct - PE queries, queue completion and signals

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [`direct.py`](../../../python/tla_dist_dsl/catccos/tla_dist/direct.py) · [简体中文](../../zh/dsl/direct.md)

PE queries read SHMEM state in the AIV scalar body or SIMT without synchronization. Use `quiet` to wait for operations issued locally on one queue. The sender calls `signal_op` to notify a peer, and the receiver waits on its local GM. See [synchronization examples](synchronization.md).

Every signature accepts the keyword-only argument `loc` of type `mlir_ir.Location | None`. It defaults to `None`. Omit it unless you need to supply a source location for MLIR.

## `my_pe`

Query the calling PE’s rank in WORLD.

```text
my_pe(*, loc: mlir_ir.Location | None = None) -> Int32
```

**Returns** `Int32`, the zero-based rank within the group.

## `n_pes`

Query the number of PEs in WORLD.

```text
n_pes(*, loc: mlir_ir.Location | None = None) -> Int32
```

**Returns** `Int32`, the number of PEs in the group.

## `team_my_pe`

Query the calling PE’s rank in the specified team.

```text
team_my_pe(team: IndexLike, *, loc: mlir_ir.Location | None = None) -> Int32
```

| Parameter | Type | Description |
| --- | --- | --- |
| `team` | `IndexLike` | Handle of a SHMEM team created by the application. |

**Returns** `Int32`, the zero-based rank within the group. Returns `-1` for `ACLSHMEM_TEAM_INVALID`.

## `team_n_pes`

Query the number of PEs in the specified team.

```text
team_n_pes(team: IndexLike, *, loc: mlir_ir.Location | None = None) -> Int32
```

| Parameter | Type | Description |
| --- | --- | --- |
| `team` | `IndexLike` | Handle of a SHMEM team created by the application. |

**Returns** `Int32`, the number of PEs in the group. Returns `-1` for `ACLSHMEM_TEAM_INVALID`.

## `has_credit`

`tla_dist.has_credit(pe, params, wqe_bb_cnt)` returns a device `Bool` in the AIV scalar body and in SIMT. It requires `UDMARemoteCopyParams`. The query does not wait, reclaim, reserve, or indicate remote buffer reuse.

Pass a positive integer constant or device integer for `wqe_bb_cnt`. Count the basic blocks (WQEBBs) needed by the actual requests. SHMEM accounts for its own guard.

| Region | Space per ordinary GET/PUT | Parameters and completion |
|---|---|---|
| AIV scalar | 1 BB per WQE after row splitting and chunking | The query reads only `qp_idx`. Include staged WQEs and control requests.  |
| SIMT | 2 BBs per cooperative DWQE regardless of thread count | Set only `qp_idx`.  |

Each SIMT thread queries independently. When guarding a cooperative operation, all participating threads must use the same queue and request size and take the same branch. This example assumes one block has exclusive access to the queue.

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=32):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        if tla_dist.has_credit(pe, params, wqe_bb_cnt=2):
            tla_dist.put_nbi_block(dst, src, pe, params)
            tla_dist.quiet_block(pe, params)
```

Serialize access to a shared physical SQ. The current SHMEM implementation requires distinct QPs for Vector and SIMT. If space is short, switch queues or wait for submitted requests to complete and retry. Split oversized batches.

## `quiet`

Wait for outstanding requests to one PE on one UDMA or RDMA queue.

```text
quiet(
    pe: IndexLike,
    params: UDMARemoteCopyParams | RDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `UDMARemoteCopyParams \| RDMARemoteCopyParams` | Match the submission backend and `qp_idx`. UDMA only uses the queue index. RDMA also requires 128 B of UB and an `event_id`. |

For [explicit UDMA groups](rma.md#submitstate), use `SUBMIT` on the last nonempty tile before calling `quiet`. You can reuse the submission parameters. `quiet` waits only for submitted requests and leaves deferred requests in UB.

Call from the issuing AIV before reusing local storage. Wait on each active `(pe, qp_idx)` pair. To coordinate remote consumption, [send a signal](#signal_op) or join an agreed collective after completion. See [parameters and events](rma.md#remotecopyparams).

```python
tla_dist.put_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
```

## `quiet_warp`

Wait for UDMA requests issued by a warp.

```text
quiet_warp(
    pe: IndexLike,
    params: UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `UDMARemoteCopyParams` | Set only `qp_idx`. Leave all other fields at their defaults. |

All threads must participate. Each warp must use the same PE and queue as its [`put_nbi_warp`](rma.md#put_nbi_warp) or [`get_nbi_warp`](rma.md#get_nbi_warp) call.Lane 0 polls for its warp. The warp proceeds in lockstep without a block barrier.

## `quiet_block`

Wait for UDMA requests issued by a block.

```text
quiet_block(
    pe: IndexLike,
    params: UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |
| `params` | `UDMARemoteCopyParams` | Set only `qp_idx`. Leave all other fields at their defaults. |

All threads must participate. Each block must use the same PE and queue as its [`put_nbi_block`](rma.md#put_nbi_block) or [`get_nbi_block`](rma.md#get_nbi_block) call.Thread 0 polls for completion, then all threads rendezvous at a block barrier.

## `signal_op`

Update an Int32 signal word on a peer.

```text
signal_op(
    signal_var: Tensor,
    signal_val: IndexLike,
    signal_op: SignalOp,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `signal_var` | `Tensor` | Local symmetric GM view identifying the first element at the matching peer address. |
| `signal_val` | `IndexLike` | Int32 value to store or add. |
| `signal_op` | `SignalOp` | Choose [`SIGNAL_SET` or `SIGNAL_ADD`](#signalop). |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

The remote word must be directly accessible. Complete the associated data transfers before publishing a ready signal. Addition requires remote atomic support on the link.

```python
tla_dist.signal_op(ready, round_id, tla_dist.SIGNAL_SET, peer)
```

## `signal_wait`

Wait for a local Int32 signal and return its observed value.

```text
signal_wait(
    signal_var: Tensor,
    signal_op: ComparisonType,
    signal_val: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> Int32
```

| Parameter | Type | Description |
| --- | --- | --- |
| `signal_var` | `Tensor` | Local GM view whose first element is the Int32 signal. |
| `signal_op` | `ComparisonType` | Return when the [comparison](#comparisontype) is true. |
| `signal_val` | `IndexLike` | Int32 comparison value. |

**Returns** `Int32`, the value that satisfied the comparison.

```python
seen = tla_dist.signal_wait(ready, tla_dist.CMP_GE, round_id)
```

## `wait_op`

Wait until the first local element satisfies the comparison.

```text
wait_op(
    signal_var: Tensor,
    signal_op: ComparisonType,
    signal_val: IndexLike | Numeric | float,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `signal_var` | `Tensor` | First element of a local GM view. Supports signed and unsigned 8-, 16-, 32- and 64-bit integers and Float32. |
| `signal_op` | `ComparisonType` | Return when the [comparison](#comparisontype) is true. |
| `signal_val` | `IndexLike \| Numeric \| float` | Use `IndexLike` for integer words at the word’s width. Floating-point comparisons use Float32. |

```python
tla_dist.wait_op(counter, tla_dist.CMP_GE, count)
```

## `wait`

Wait until the first local element differs from the given value.

```text
wait(
    signal_var: Tensor,
    signal_val: IndexLike | Numeric | float,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `signal_var` | `Tensor` | First element of a local GM view. Supports signed and unsigned 8-, 16-, 32- and 64-bit integers and Float32. |
| `signal_val` | `IndexLike \| Numeric \| float` | Use `IndexLike` for integer words at the word’s width. Floating-point comparisons use Float32. |

```python
tla_dist.wait(counter, 0)
```

## `SignalOp`

Pass this `IntEnum` to [`signal_op`](#signal_op). Both `SIGNAL_SET` and `SIGNAL_ADD` are available directly.

| Member | Value | Operation |
| --- | --- | --- |
| `SIGNAL_SET` | 0 | `word = signal_val` |
| `SIGNAL_ADD` | 1 | `word += signal_val` |

## `ComparisonType`

Pass an `IntEnum` member such as `CMP_GE` to [`signal_wait`](#signal_wait) and [`wait_op`](#wait_op). The left operand `word` is the first element of the local GM view.

| Member | Value | Exit condition |
| --- | --- | --- |
| `CMP_EQ` | 0 | `word == signal_val` |
| `CMP_NE` | 1 | `word != signal_val` |
| `CMP_GT` | 2 | `word > signal_val` |
| `CMP_GE` | 3 | `word >= signal_val` |
| `CMP_LT` | 4 | `word < signal_val` |
| `CMP_LE` | 5 | `word <= signal_val` |
