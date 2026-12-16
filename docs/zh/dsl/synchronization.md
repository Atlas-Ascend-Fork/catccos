# 同步与信号

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [English](../../en/dsl/synchronization.md)

先确定等待的范围。单个发送方等待队列完成、接收方等待数据就绪、多个 rank 会合是三种不同的操作。以下接口在 `tla.vector()` 的标量区域调用。

| 目的 | 谁调用 | 接口 |
| --- | --- | --- |
| 复用发送缓冲区 | 提交 UDMA 或 RDMA 请求的 AIV | [`quiet`](direct.md#quiet) |
| 消费远端写入的数据 | 发送方发布标志，接收方检查本地标志 | [`signal_op`](direct.md#signal_op) 配合 [`signal_wait`](direct.md#signal_wait) 或 [`wait_op`](direct.md#wait_op) |
| 等待参与者到达同一点 | team 内或 WORLD 内所有参与者 | [`sync`](collective.md#sync) 或 [`sync_all`](collective.md#sync_all) |
| 等待后端传输完成并会合 | team 内或 WORLD 内所有参与者 | [`barrier`](collective.md#barrier) 或 [`barrier_all`](collective.md#barrier_all) |

## quiet

每个 AIV 等待自己提交的 `(pe, qp_idx)`。多队列时，分别调用 [`quiet`](direct.md#quiet)。接收方依据发送方发布的标志决定何时消费数据。MTE 则通过[流水事件](rma.md#mteremotecopyparams)保护 UB。

在 SIMT 中，根据提交范围选择 [`quiet_warp`](direct.md#quiet_warp) 或 [`quiet_block`](direct.md#quiet_block)。

## signal_op

两端应约定一块对称 Int32 标志和递增的 `epoch`，初值低于本轮值。下面的片段假定一个发送 AIV 负责这一块数据，只使用一个 QP，且链路支持对端信号 SET。发送方等待数据搬运完成再发布标记。接收方等本地标记后再消费。多个 AIV 或 QP 共同写一块数据时，发布者必须先收齐它们的完成通知。

发送端在 `tla.vector()` 中提交 PUT，等待完成后设置标志。

```python
params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0, ub_workspace=scratch, event_id=0)
tla_dist.put_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
tla_dist.signal_op(flag, epoch, tla_dist.SIGNAL_SET, peer)
```

接收端在 `tla.vector()` 中等待本地标志达到目标值。

```python
seen = tla_dist.signal_wait(flag, tla_dist.CMP_GE, epoch)
```

多源场景可为每个来源分配一个标志槽。[QuantMatmul-AllToAll](quant_matmul_alltoall.md) 用网络 PUT 发布轮次标志，具体实现见 [hierarchical_ready.py](../../../python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py)。

## sync

所有参与者必须匹配调用。在 `tla.vector()` 的标量部分执行。下列函数均返回 `None`。`team` 是已创建的 SHMEM team 句柄，省略表示 WORLD。

| 设备接口 | 语义 |
| --- | --- |
| `sync(transport="auto", team=None)` | team 成员会合。支持 auto、mte、rdma。也可写 sync(team)。 |
| `sync_all(transport="auto")` | WORLD 会合，后端选择同 sync。 |
| `barrier(transport="auto", team=None)` | 先执行后端完成等待，再做 team 会合。支持 auto、rdma。也可写 barrier(team)。 |
| `barrier_all(transport="auto")` | 在 WORLD 范围执行 barrier。 |

- `sync(transport="auto")` 按直连可达性选择 MTE 或 MTE/RDMA 信号交换，只保证参与者会合。
- `barrier(transport="auto")` 对 RDMA 等待 QP0。`barrier(transport="rdma")` 等待发往 team 内其他成员的所有 RDMA QP。使用 UDMA 多 QP 时，按对端和 QP 分别执行 `quiet`。
- 请传入有效的 team 句柄。显式 RDMA 集合操作遇到 `ACLSHMEM_TEAM_INVALID`（-1）直接返回。

## sync

同一 team 的所有参与者按相同顺序调用[集合接口](collective.md)。若各发送方已逐一等待相关队列完成，可以用 `sync(team)` 会合。需要在会合前由后端等待传输完成时，根据队列范围选择 [`barrier`](collective.md#barrier) 或 [`barrier_all`](collective.md#barrier_all)。

例如，所有 rank 都参与、每个 AIV 已等待自己负责的队列后，可用以下调用建立全局同步点。

```python
tla_dist.sync_all()
```
