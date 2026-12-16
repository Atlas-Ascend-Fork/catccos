# Synchronization and signals

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [简体中文](../../zh/dsl/synchronization.md)

Choose the scope of the wait. Completing a send queue, notifying a receiver and synchronizing a group are separate operations. Call the following functions in the scalar body of `tla.vector()`.

| Goal | Caller | API |
| --- | --- | --- |
| Reuse a send buffer | AIV that submitted the UDMA or RDMA requests | [`quiet`](direct.md#quiet) |
| Consume data written by a peer | Sender publishes a flag and receiver checks its local flag | [`signal_op`](direct.md#signal_op) with [`signal_wait`](direct.md#signal_wait) or [`wait_op`](direct.md#wait_op) |
| Wait for participants to arrive | All members of the team or WORLD | [`sync`](collective.md#sync) or [`sync_all`](collective.md#sync_all) |
| Wait for backend completion and meet at a barrier | All members of the team or WORLD | [`barrier`](collective.md#barrier) or [`barrier_all`](collective.md#barrier_all) |

## quiet

Each AIV calls [`quiet`](direct.md#quiet) for every `(pe, qp_idx)` it used. A receiver can use a flag from the sender to decide when to consume the payload. MTE uses [pipeline events](rma.md#mteremotecopyparams) to protect UB storage.

In SIMT, match the submission scope with [`quiet_warp`](direct.md#quiet_warp) or [`quiet_block`](direct.md#quiet_block).

## signal_op

Reserve a symmetric Int32 flag and agree on an increasing `epoch`, initially greater than the flag value. The fragments assume a single sending AIV and QP for this payload and a link supporting remote signal SET. The sender waits for the transfer before publishing readiness. The receiver waits on its local flag before consuming the payload. If several AIVs or QPs contribute, the publisher must first account for every contribution.

In `tla.vector()`, the sender submits a PUT and sets the flag after completion.

```python
params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0, ub_workspace=scratch, event_id=0)
tla_dist.put_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
tla_dist.signal_op(flag, epoch, tla_dist.SIGNAL_SET, peer)
```

In `tla.vector()`, the receiver waits for its local flag to reach the target value.

```python
seen = tla_dist.signal_wait(flag, tla_dist.CMP_GE, epoch)
```

For multiple sources, allocate a separate flag slot per source. [QuantMatmul-AllToAll](quant_matmul_alltoall.md) sends epochs with network PUTs. See [hierarchical_ready.py](../../../python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py).

## sync

Make matching calls across participants from the scalar body of `tla.vector()`. These functions return `None`. Pass a live SHMEM team handle for `team`. Omit it to select WORLD.

| Device API | Semantics |
| --- | --- |
| `sync(transport="auto", team=None)` | Team rendezvous. Accepts auto, mte or rdma. Also accepts sync(team). |
| `sync_all(transport="auto")` | WORLD rendezvous with the same transports as sync. |
| `barrier(transport="auto", team=None)` | Backend completion wait followed by team rendezvous. Accepts auto or rdma, or barrier(team). |
| `barrier_all(transport="auto")` | Barrier across WORLD. |

- `sync(transport="auto")` uses MTE when all participants are directly reachable and a mixed MTE/RDMA signal exchange otherwise. It provides rendezvous only.
- `barrier(transport="auto")` drains RDMA QP0. `barrier(transport="rdma")` drains all RDMA QPs to the other team members. For multi-QP UDMA, call `quiet` for each peer and QP.
- Supply a live team handle. Explicit RDMA collectives return immediately for `ACLSHMEM_TEAM_INVALID` (-1).

## sync

Every participating PE calls [collective operations](collective.md) in the same order. Use `sync(team)` when the senders have already waited on all relevant queues. To complete transfers as part of the rendezvous, check queue coverage in [`barrier`](collective.md#barrier) or [`barrier_all`](collective.md#barrier_all).

For example, after every AIV has waited for its own queues, all ranks can join the following global synchronization point.

```python
tla_dist.sync_all()
```
