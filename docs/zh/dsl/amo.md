# amo - 原子操作

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [`amo.py`](../../../python/tla_dist_dsl/catccos/tla_dist/amo.py) · [English](../../en/dsl/amo.md)

累加 FP32 数据时设置搬运参数 `atomic_mode`。更新 Int32 信号时调用 `signal_op`。

## `atomic_mode`

设置 `atomic_mode=tla.params.AtomicMode.ADD` 后，搬运时会把源元素累加到对应目的元素上。多个来源可共同更新一个 FP32 输出分片。先初始化目的张量，并保证所有参与者都能看到初值。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE`（默认）覆盖目的值，`ADD` 累加至目的值。 |

在 AIV 标量区将 [`MTERemoteCopyParams`](rma.md#mteremotecopyparams) 传给 [`get_nbi`](rma.md#get_nbi) 或 [`put_nbi`](rma.md#put_nbi)。源、目的都用 FP32，目的位于 GM。`compact` 必须为 `False`。跨卡累加要求链路支持 P2P DMA_ADD。

```python
params = tla_dist.params.MTERemoteCopyParams(
    atomic_mode=tla.params.AtomicMode.ADD, ub_workspace=scratch, event_id=0
)
tla_dist.put_nbi(dst, src, peer, params)
```

上述 GM→GM 片段在 `tla.vector()` 内执行。`scratch` 是独立的 FP32 UB 空间。复用前等待 MTE3 完成，读取累加结果前，确认所有来源均已完成写入。参见 [Matmul-ReduceScatter](../../../python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py)。

## `SIGNAL_ADD`

`SIGNAL_ADD` 是 [`SignalOp`](direct.md#signalop) 的成员。把它作为 [`signal_op`](direct.md#signal_op) 的第三个参数传入，可以更新一个 Int32 计数器。目标链路须支持该操作。

```python
tla_dist.signal_op(counter, 1, tla_dist.SIGNAL_ADD, peer)
```

用计数器表示数据就绪时，每个发送方先等待自己的数据传输完成，再更新计数。接收方可用 [`signal_wait`](direct.md#signal_wait) 等待计数达到目标值。
