# amo - Atomic operations

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [`amo.py`](../../../python/tla_dist_dsl/catccos/tla_dist/amo.py) · [简体中文](../../zh/dsl/amo.md)

Set `atomic_mode` to accumulate FP32 data during a copy. Use `signal_op` to update an Int32 signal.

## `atomic_mode`

Set `atomic_mode=tla.params.AtomicMode.ADD` to add each source element to the corresponding destination element during a copy. Multiple senders can accumulate contributions to one FP32 output shard. Initialize the destination and make that value visible to all participants first.

| Parameter | Type | Description |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` (default) overwrites the destination. `ADD` accumulates into it. |

In the AIV scalar body, pass [`MTERemoteCopyParams`](rma.md#mteremotecopyparams) to [`get_nbi`](rma.md#get_nbi) or [`put_nbi`](rma.md#put_nbi). Both tensors must use FP32, the destination must reside in GM and `compact` must be `False`. Peer accumulation requires P2P DMA_ADD support.

```python
params = tla_dist.params.MTERemoteCopyParams(
    atomic_mode=tla.params.AtomicMode.ADD, ub_workspace=scratch, event_id=0
)
tla_dist.put_nbi(dst, src, peer, params)
```

This GM-to-GM fragment runs inside `tla.vector()`. Reserve FP32 UB storage for `scratch`. Wait for MTE3 before reusing it and for all contributors before reading the sum. See [Matmul-ReduceScatter](../../../python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py).

## `SIGNAL_ADD`

`SIGNAL_ADD` is a member of [`SignalOp`](direct.md#signalop). Pass it as the third argument of [`signal_op`](direct.md#signal_op) to increment an Int32 counter on a link that supports remote addition.

```python
tla_dist.signal_op(counter, 1, tla_dist.SIGNAL_ADD, peer)
```

For a ready counter, each sender completes its data transfers before incrementing the counter. The receiver can use [`signal_wait`](direct.md#signal_wait) to wait for the target count.
