# direct - PE 查询、队列完成与信号

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [`direct.py`](../../../python/tla_dist_dsl/catccos/tla_dist/direct.py) · [English](../../en/dsl/direct.md)

PE 查询可在 AIV 标量区和 SIMT 中调用，读取 SHMEM 状态，不触发同步。`quiet` 等待本卡提交到指定队列的操作。发送方用 `signal_op` 通知对端，接收方在自己的 GM 上等待。见[同步示例](synchronization.md)。

签名中的 `loc` 是仅限关键字的可选参数，类型为 `mlir_ir.Location | None`，默认值为 `None`。它记录 MLIR 源位置，普通调用可省略。

## `my_pe`

查询当前 PE 在 WORLD 中的编号。

```text
my_pe(*, loc: mlir_ir.Location | None = None) -> Int32
```

**返回值**　`Int32`，从 0 开始的组内编号。

## `n_pes`

查询 WORLD 的 PE 数量。

```text
n_pes(*, loc: mlir_ir.Location | None = None) -> Int32
```

**返回值**　`Int32`，组内 PE 总数。

## `team_my_pe`

查询当前 PE 在指定 team 中的编号。

```text
team_my_pe(team: IndexLike, *, loc: mlir_ir.Location | None = None) -> Int32
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `team` | `IndexLike` | 已创建的 SHMEM team 句柄。 |

**返回值**　`Int32`，从 0 开始的组内编号。传入 `ACLSHMEM_TEAM_INVALID` 时返回 `-1`。

## `team_n_pes`

查询指定 team 的 PE 数量。

```text
team_n_pes(team: IndexLike, *, loc: mlir_ir.Location | None = None) -> Int32
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `team` | `IndexLike` | 已创建的 SHMEM team 句柄。 |

**返回值**　`Int32`，组内 PE 总数。传入 `ACLSHMEM_TEAM_INVALID` 时返回 `-1`。

## `has_credit`

`tla_dist.has_credit(pe, params, wqe_bb_cnt)` 在 AIV 标量区和 SIMT 中均返回设备端 `Bool`。只支持 `UDMARemoteCopyParams`。查询不等待、不回收、不预留，也不表示远端缓冲区可复用。

`wqe_bb_cnt` 接受正整数常量或设备端整数，单位为发送队列基本块（WQEBB）。调用方按实际请求计数，无需另加 SHMEM 安全余量。

| 调用区域 | 每条普通 GET/PUT 的占用 | 参数及完成等待 |
|---|---|---|
| AIV 标量区 | 分行、分块后每条 WQE 占 1 BB | 查询只读取 `qp_idx`。计入已暂存的 WQE 和控制请求。 |
| SIMT | 每条协作提交的 DWQE 占 2 BB，按请求计数，与线程数无关 | 仅可设置 `qp_idx`。 |

SIMT 查询由各线程独立执行。用结果控制协作操作时，所有参与线程必须使用相同的队列、请求量并进入相同分支。以下示例假定只有一个 block 访问该队列。

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=32):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        if tla_dist.has_credit(pe, params, wqe_bb_cnt=2):
            tla_dist.put_nbi_block(dst, src, pe, params)
            tla_dist.quiet_block(pe, params)
```

对同一物理 SQ 的访问须串行。当前 SHMEM 要求 Vector 与 SIMT 使用不同的 QP。额度不足时可切换队列，或等待已提交请求完成后重查。超出容量的批次须拆分。

## `quiet`

等待发往指定 PE 的 UDMA 或 RDMA 队列完成已提交的请求。

```text
quiet(
    pe: IndexLike,
    params: UDMARemoteCopyParams | RDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `UDMARemoteCopyParams \| RDMARemoteCopyParams` | 后端与 `qp_idx` 须和提交时相同。UDMA 仅读取队列编号，RDMA 还需 128 B UB 和 `event_id`。 |

使用 [UDMA 显式提交](rma.md#submitstate)时，最后一个非空 tile 使用 `SUBMIT`，随后可复用提交参数调用 `quiet`。`quiet` 只等待已提交的请求，暂存在 UB 中的请求仍未提交。

由提交请求的 AIV 在复用本地缓冲区前调用。多队列场景下逐一等待所有相关的 `(pe, qp_idx)`。如需对端开始消费数据，完成后再[发送信号](#signal_op)或参加约定的集合操作。参见[参数与事件](rma.md#remotecopyparams)。

```python
tla_dist.put_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
```

## `quiet_warp`

等待 warp 协作提交的 UDMA 请求完成。

```text
quiet_warp(
    pe: IndexLike,
    params: UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `UDMARemoteCopyParams` | 仅设置 `qp_idx`，其余字段使用默认值。 |

所有线程都要参与。同一 warp 使用与 [`put_nbi_warp`](rma.md#put_nbi_warp) 或 [`get_nbi_warp`](rma.md#get_nbi_warp) 相同的 PE 和队列。各 warp 由 lane 0 轮询完成状态，组内线程同步前进。不同 warp 之间没有额外屏障。

## `quiet_block`

等待 block 协作提交的 UDMA 请求完成。

```text
quiet_block(
    pe: IndexLike,
    params: UDMARemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `UDMARemoteCopyParams` | 仅设置 `qp_idx`，其余字段使用默认值。 |

所有线程都要参与。同一 block 使用与 [`put_nbi_block`](rma.md#put_nbi_block) 或 [`get_nbi_block`](rma.md#get_nbi_block) 相同的 PE 和队列。线程 0 轮询完成状态，随后整个 block 的线程在屏障会合。

## `signal_op`

更新指定 PE 上的 Int32 信号字。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `signal_var` | `Tensor` | 本地对称 GM 视图。更新对端对应视图的首个 Int32 元素。 |
| `signal_val` | `IndexLike` | 写入值或增量，按 Int32 传递。 |
| `signal_op` | `SignalOp` | 选择 [`SIGNAL_SET` 或 `SIGNAL_ADD`](#signalop)。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

目标信号字需要可直接访问。用信号发布数据前，先确认关联的数据搬运完成。累加还要求链路支持远端原子加。

```python
tla_dist.signal_op(ready, round_id, tla_dist.SIGNAL_SET, peer)
```

## `signal_wait`

等待本地 Int32 信号满足条件并返回观测值。

```text
signal_wait(
    signal_var: Tensor,
    signal_op: ComparisonType,
    signal_val: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> Int32
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `signal_var` | `Tensor` | 本地 GM 视图，检查第一个 Int32 元素。 |
| `signal_op` | `ComparisonType` | 满足该[比较条件](#comparisontype)时返回。 |
| `signal_val` | `IndexLike` | 比较用的 Int32 值。 |

**返回值**　`Int32`，使比较成立的实际信号值。

```python
seen = tla_dist.signal_wait(ready, tla_dist.CMP_GE, round_id)
```

## `wait_op`

等待本地首元素满足指定的比较条件。

```text
wait_op(
    signal_var: Tensor,
    signal_op: ComparisonType,
    signal_val: IndexLike | Numeric | float,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `signal_var` | `Tensor` | 本地 GM 视图的首元素。支持 8、16、32、64 位有符号或无符号整数和 Float32。 |
| `signal_op` | `ComparisonType` | 满足该[比较条件](#comparisontype)时返回。 |
| `signal_val` | `IndexLike \| Numeric \| float` | 整数用 `IndexLike`，位宽与首元素一致。浮点值转换为 Float32。 |

```python
tla_dist.wait_op(counter, tla_dist.CMP_GE, count)
```

## `wait`

等待本地首元素与给定值不相等。

```text
wait(
    signal_var: Tensor,
    signal_val: IndexLike | Numeric | float,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `signal_var` | `Tensor` | 本地 GM 视图的首元素。支持 8、16、32、64 位有符号或无符号整数和 Float32。 |
| `signal_val` | `IndexLike \| Numeric \| float` | 整数用 `IndexLike`，位宽与首元素一致。浮点值转换为 Float32。 |

```python
tla_dist.wait(counter, 0)
```

## `SignalOp`

传给 [`signal_op`](#signal_op) 的 `IntEnum`。可直接使用 `SIGNAL_SET` 和 `SIGNAL_ADD`。

| 成员 | 值 | 操作 |
| --- | --- | --- |
| `SIGNAL_SET` | 0 | `word = signal_val` |
| `SIGNAL_ADD` | 1 | `word += signal_val` |

## `ComparisonType`

传给 [`signal_wait`](#signal_wait) 和 [`wait_op`](#wait_op) 的 `IntEnum`。左值 `word` 是本地 GM 视图的首元素。请传枚举成员，如 `CMP_GE`。

| 成员 | 值 | 结束等待的条件 |
| --- | --- | --- |
| `CMP_EQ` | 0 | `word == signal_val` |
| `CMP_NE` | 1 | `word != signal_val` |
| `CMP_GT` | 2 | `word > signal_val` |
| `CMP_GE` | 3 | `word >= signal_val` |
| `CMP_LT` | 4 | `word < signal_val` |
| `CMP_LE` | 5 | `word <= signal_val` |
