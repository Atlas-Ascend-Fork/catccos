# collective - 集合同步

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [`collective.py`](../../../python/tla_dist_dsl/catccos/tla_dist/collective.py) · [English](../../en/dsl/collective.md)

在 AIV 标量区调用。同一 team 的所有成员必须按相同顺序调用，每张卡上参与 kernel 的所有 AIV 都要到达集合操作。WORLD 包含当前 SHMEM 实例的全部 PE。

签名中的 `loc` 是仅限关键字的可选参数，类型为 `mlir_ir.Location | None`，默认值为 `None`。它记录 MLIR 源位置，普通调用可省略。

显式指定 `"rdma"` 时，请先确认 [SHMEM 已选择可用的 RDMA 后端](build.md)。该路径收到 `ACLSHMEM_TEAM_INVALID`（`-1`）时跳过 team 操作。参与者应传入有效的 team 句柄。RDMA 同步使用 SHMEM 配置的 UB 和事件，避免与 kernel 的在用资源重叠。参见[集合与信号测试](../../../python/tla_dist_dsl/tests/end_to_end/test_sync_signal.py)。

## `sync`

等待指定 team 的成员到达同步点。

```text
sync(
    transport: str | IndexLike = "auto",
    team: IndexLike | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `transport` | `str \| IndexLike` | 默认 `"auto"`。可选 `"auto"`、`"mte"`、`"rdma"`。 |
| `team` | `IndexLike \| None` | SHMEM team 句柄。`None`（默认）表示 WORLD。 |

`"auto"` 按可达性选择直连 MTE 或 MTE/RDMA 信号交换。`"mte"` 要求参与者之间可直访。`"rdma"` 使用 RDMA 交换信号。消费已提交的搬运结果前，需另行[等待传输完成](synchronization.md)。

`sync(team)` 等同于 `sync("auto", team)`。单个整数实参表示 team 句柄。

```python
tla_dist.sync("mte", team)
```

## `sync_all`

等待 WORLD 全部成员到达同步点。

```text
sync_all(transport: str = "auto", *, loc: mlir_ir.Location | None = None) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `transport` | `str` | 默认 `"auto"`。可选 `"auto"`、`"mte"`、`"rdma"`。 |

`"auto"` 按可达性选择直连 MTE 或 MTE/RDMA 信号交换。`"mte"` 要求参与者之间可直访。`"rdma"` 使用 RDMA 交换信号。消费已提交的搬运结果前，需另行[等待传输完成](synchronization.md)。

```python
tla_dist.sync_all("mte")
```

## `barrier`

先等待所选后端的通信完成，再让指定 team 的成员会合。

```text
barrier(
    transport: str | IndexLike = "auto",
    team: IndexLike | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `transport` | `str \| IndexLike` | 默认 `"auto"`。可选 `"auto"`、`"rdma"`。 |
| `team` | `IndexLike \| None` | SHMEM team 句柄。`None`（默认）表示 WORLD。 |

`"auto"` 先同步本卡 AIV，再由 AIV 0 执行 SHMEM quiet，随后按拓扑会合。自动路径对 RDMA 和直连 UDMA 等待 QP0。`"rdma"` 等待发往组内其他成员的全部 RDMA QP，再交换同步信号。

其他活跃队列须在会合前由提交者逐一[等待完成](direct.md#quiet)。

`barrier(team)` 等同于 `barrier("auto", team)`。单个整数实参表示 team 句柄。

```python
tla_dist.barrier(team=team)
```

## `barrier_all`

先等待所选后端的通信完成，再让 WORLD 全部成员会合。

```text
barrier_all(transport: str = "auto", *, loc: mlir_ir.Location | None = None) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `transport` | `str` | 默认 `"auto"`。可选 `"auto"`、`"rdma"`。 |

`"auto"` 先同步本卡 AIV，再由 AIV 0 执行 SHMEM quiet，随后按拓扑会合。自动路径对 RDMA 和直连 UDMA 等待 QP0。`"rdma"` 等待发往组内其他成员的全部 RDMA QP，再交换同步信号。

其他活跃队列须在会合前由提交者逐一[等待完成](direct.md#quiet)。

```python
tla_dist.barrier_all()
```
