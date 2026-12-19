# rma - 单边远端读写

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [`rma.py`](../../../python/tla_dist_dsl/catccos/tla_dist/rma.py) · [English](../../en/dsl/rma.md)

`put` 把本地源写入目标 PE，`get` 从源 PE 读到本地。两者都先传目的张量，再传源张量。对端操作数用本地对称 GM 视图表达，接口会根据 `pe` 定位对端地址。

| 调用场景 | 本地内存 | 传输方式 | 完成条件 |
| --- | --- | --- | --- |
| AIV 标量区 `put` / `get` | GM | SHMEM 按 PE 选择后端 | 阻塞返回 |
| AIV 标量区 `put_nbi` / `get_nbi` | GM，MTE 也可用 UB | 必传[搬运参数](#remotecopyparams) | MTE 使用流水事件，UDMA 和 RDMA 使用 [`quiet`](direct.md#quiet) |
| SIMT 单线程 | GM 或 UB | MTE，NBI 省略 `params` 或传 `None` | 返回后可复用 PUT 源、读取 GET 目的 |
| SIMT warp / block | MTE 用 GM 或 UB，UDMA 用 GM | 阻塞调用使用 MTE，NBI 必传 MTE 或 UDMA 参数 | MTE 同上，UDMA 调用同范围的 [`quiet_warp`](direct.md#quiet_warp) 或 [`quiet_block`](direct.md#quiet_block) |

接口根据所在区域生成 IR，例如 `put` 在 AIV 标量区生成 `tla_dist.put`，在 SIMT 中生成 `tla_dist.simt_put`。SIMT 搬运由 `scope` 区分单线程、warp 和 block。

## 视图和类型

- `p` 和 `g` 使用单元素视图。`put`、`get` 及所有 SIMT 搬运使用逻辑长度已知的连续一维或二维视图。源、目的类型相同，按物理地址顺序从各视图起点复制两者元素数的较小值，最多 `UINT32_MAX` 个元素。
- 标量读写和连续搬运支持 `Float16`、`BFloat16`、`Float32`、`Int8`、`Int16`、`Int32`、`Int64` 及对应的无符号类型 `UInt8`、`UInt16`、`UInt32`、`UInt64`。`Char` 是 `tla.Int8` 的别名。
- AIV 标量区的 `put_nbi`、`get_nbi` 按二维 tile 搬运，额外支持 `Float64`。源、目的类型相同，均为列步长为 1 的行主序视图，允许行填充和动态行步长。行数、列数分别取两个视图的较小值。普通搬运保留数据位模式。

签名中的 `loc` 是仅限关键字的可选参数，类型为 `mlir_ir.Location | None`，默认值为 `None`。它记录 MLIR 源位置，普通调用可省略。

## `p`

向指定 PE 直接写入一个标量。

```text
p(
    dst: Tensor,
    src: Numeric | float,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 对端单元素对称 GM 视图。 |
| `src` | `Numeric \| float` | 写入的标量，自动转换为 `dst` 的元素类型。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

需要直连映射。SIMT 中每个调用线程分别执行一次写入。

```python
tla_dist.p(dst, 1, peer)
```

## `g`

从指定 PE 直接读取一个标量。

```text
g(src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> Numeric
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `src` | `Tensor` | 对端单元素对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

**返回值**　`Numeric`，类型与 `src` 的元素类型相同。

需要直连映射。SIMT 中每个调用线程分别执行一次读取。

```python
value = tla_dist.g(src, peer)
```

## `put`

将本地连续数据阻塞写入对端。

```text
put(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 目的 PE 上的对称 GM 视图。 |
| `src` | `Tensor` | 本地源视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

AIV 标量区使用 GM→GM。SHMEM 依据配置选择 SDMA、UDMA、MTE 或 RoCE。MTE 默认占用 UB 起始 16 KiB 和事件 0，请避开这些资源。若可能选到 UDMA，每次调用最多 256 MiB，超出时按相同元素偏移手动拆分源和目的视图。SIMT 中每个线程通过 MTE 搬运，本地可用 GM 或 UB。

```python
tla_dist.put(dst, src, peer)
```

## `get`

阻塞读取对端连续数据到本地。

```text
get(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 本地目的视图。 |
| `src` | `Tensor` | 源 PE 上的对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

AIV 标量区使用 GM→GM。SHMEM 依据配置选择 SDMA、UDMA、MTE 或 RoCE。MTE 默认占用 UB 起始 16 KiB 和事件 0，请避开这些资源。若可能选到 UDMA，每次调用最多 256 MiB，超出时按相同元素偏移手动拆分源和目的视图。SIMT 中每个线程通过 MTE 搬运，本地可用 GM 或 UB。

```python
tla_dist.get(dst, src, peer)
```

## `put_nbi`

提交从本地到对端的非阻塞写入。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 目的 PE 上的对称 GM 视图。 |
| `src` | `Tensor` | 本地源视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `RemoteCopyParams \| None` | AIV 标量区必传 [MTE](#mteremotecopyparams)、[UDMA](#udmaremotecopyparams) 或 [RDMA](#rdmaremotecopyparams) 参数。SIMT 单线程只能省略或传 `None`。 |

AIV 标量区支持 GM→GM，MTE 还支持 UB→GM。网络搬运按请求上限拆分，复用缓冲区前按 PE 和 QP 调用 [`quiet`](direct.md#quiet)。SIMT 单线程使用连续视图和 MTE。

对端消费数据前还需[就绪通知](synchronization.md#signal_op)。

```python
params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0, ub_workspace=scratch, event_id=0)
tla_dist.put_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
```

## `get_nbi`

提交从对端到本地的非阻塞读取。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 本地目的视图。 |
| `src` | `Tensor` | 源 PE 上的对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `RemoteCopyParams \| None` | AIV 标量区必传 [MTE](#mteremotecopyparams)、[UDMA](#udmaremotecopyparams) 或 [RDMA](#rdmaremotecopyparams) 参数。SIMT 单线程只能省略或传 `None`。 |

AIV 标量区支持 GM→GM，MTE 还支持 GM→UB。网络搬运按请求上限拆分，复用缓冲区前按 PE 和 QP 调用 [`quiet`](direct.md#quiet)。SIMT 单线程使用连续视图和 MTE。

```python
params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0, ub_workspace=scratch, event_id=0)
tla_dist.get_nbi(dst, src, peer, params)
tla_dist.quiet(peer, params)
```

## `put_warp`

warp 协作通过 MTE 阻塞写入对端。

```text
put_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 目的 PE 上的对称 GM 视图。 |
| `src` | `Tensor` | 本地源视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

同一 warp 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。MTE warp 实现包含 block 屏障，整个 block 的线程都要到达该调用。

```python
tla_dist.put_warp(dst, src, peer)
```

## `get_warp`

warp 协作通过 MTE 阻塞读取对端数据。

```text
get_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 本地目的视图。 |
| `src` | `Tensor` | 源 PE 上的对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

同一 warp 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。MTE warp 实现包含 block 屏障，整个 block 的线程都要到达该调用。

```python
tla_dist.get_warp(dst, src, peer)
```

## `put_block`

block 协作通过 MTE 阻塞写入对端。

```text
put_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 目的 PE 上的对称 GM 视图。 |
| `src` | `Tensor` | 本地源视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

同一 block 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。整个 block 的线程都要参与。

```python
tla_dist.put_block(dst, src, peer)
```

## `get_block`

block 协作通过 MTE 阻塞读取对端数据。

```text
get_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 本地目的视图。 |
| `src` | `Tensor` | 源 PE 上的对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

同一 block 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。整个 block 的线程都要参与。

```python
tla_dist.get_block(dst, src, peer)
```

## `put_nbi_warp`

warp 协作通过 MTE 或 UDMA 非阻塞写入对端。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 目的 PE 上的对称 GM 视图。 |
| `src` | `Tensor` | 本地源视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | 必传。使用默认的 MTE 参数，或仅设置 UDMA 的 `qp_idx`。 |

同一 warp 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。MTE warp 实现包含 block 屏障，整个 block 的线程都要到达该调用。

[UDMA](#udmaremotecopyparams) 仅支持 GM→GM，单次 2 B 至 256 MiB。用相同的 PE 和 QP 调用 [`quiet_warp`](direct.md#quiet_warp) 后再复用本地缓冲区。

```python
tla_dist.put_nbi_warp(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `get_nbi_warp`

warp 协作通过 MTE 或 UDMA 非阻塞读取对端数据。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 本地目的视图。 |
| `src` | `Tensor` | 源 PE 上的对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | 必传。使用默认的 MTE 参数，或仅设置 UDMA 的 `qp_idx`。 |

同一 warp 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。MTE warp 实现包含 block 屏障，整个 block 的线程都要到达该调用。

[UDMA](#udmaremotecopyparams) 仅支持 GM→GM，单次 2 B 至 256 MiB。用相同的 PE 和 QP 调用 [`quiet_warp`](direct.md#quiet_warp) 后再复用本地缓冲区。

```python
tla_dist.get_nbi_warp(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `put_nbi_block`

block 协作通过 MTE 或 UDMA 非阻塞写入对端。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 目的 PE 上的对称 GM 视图。 |
| `src` | `Tensor` | 本地源视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | 必传。使用默认的 MTE 参数，或仅设置 UDMA 的 `qp_idx`。 |

同一 block 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。整个 block 的线程都要参与。

[UDMA](#udmaremotecopyparams) 仅支持 GM→GM，单次 2 B 至 256 MiB。用相同的 PE 和 QP 调用 [`quiet_block`](direct.md#quiet_block) 后再复用本地缓冲区。

```python
tla_dist.put_nbi_block(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `get_nbi_block`

block 协作通过 MTE 或 UDMA 非阻塞读取对端数据。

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

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dst` | `Tensor` | 本地目的视图。 |
| `src` | `Tensor` | 源 PE 上的对称 GM 视图。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |
| `params` | `MTERemoteCopyParams \| UDMARemoteCopyParams` | 必传。使用默认的 MTE 参数，或仅设置 UDMA 的 `qp_idx`。 |

同一 block 的线程使用完全相同的参数。MTE 本地端可用 GM 或 UB。整个 block 的线程都要参与。

[UDMA](#udmaremotecopyparams) 仅支持 GM→GM，单次 2 B 至 256 MiB。用相同的 PE 和 QP 调用 [`quiet_block`](direct.md#quiet_block) 后再复用本地缓冲区。

```python
tla_dist.get_nbi_block(dst, src, peer, tla_dist.params.MTERemoteCopyParams())
```

## `RemoteCopyParams`

`RemoteCopyParams` 是 `get_nbi` 和 `put_nbi` 搬运参数的基类。

从 [`params`](../../../python/tla_dist_dsl/catccos/tla_dist/params.py) 选择 [MTE](#mteremotecopyparams)、[UDMA](#udmaremotecopyparams) 或 [RDMA](#rdmaremotecopyparams)。各子类的字段按构造顺序列出。

## `MTERemoteCopyParams`

指定 MTE 搬运的中转空间、事件和写入方式。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | 默认 `NONE`。`ADD` 的限制见[原子累加](amo.md#atomic_mode)。 |
| `compact` | `bool` | 默认 `False`。仅 UB→GM PUT 可设为 `True`，按字节紧密排布源数据。 |
| `ub_workspace` | `Tensor \| None` | 默认 `None`。中转 UB 与数据同类型，每行补齐至 32 B 的整数倍。 |
| `event_id` | `int \| None` | 默认 `None`。显式指定时传入 0 至 7 的编译期整数。 |

AIV 标量区 GM→GM 须同时传 `ub_workspace` 和 `event_id`。GM→UB GET 和 UB→GM PUT 均省略这两项。SIMT 协作调用只传默认构造的 `MTERemoteCopyParams()`。

## `UDMARemoteCopyParams`

选择 GM→GM 搬运的 UDMA 队列。AIV 标量区提交请求时须同时传入 `ub_workspace` 和 `event_id`。

```text
params.UDMARemoteCopyParams(
    atomic_mode=tla.params.AtomicMode.NONE, qp_idx=0, ub_workspace=None, event_id=None,
    *, action=params.Action.IMMEDIATE, submit_state=None, op_config=params.UDMAOpConfig(),
)
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | 仅支持默认值 `NONE`。 |
| `qp_idx` | `IndexLike` | 队列编号，默认 0。取值须小于配置的 QP 数且非负。 |
| `ub_workspace` | `Tensor \| None` | 默认 `None`。控制用 UB 的起点按 32 B 对齐。 |
| `event_id` | `int \| None` | 默认 `None`。显式指定时传入 0 至 7 的编译期整数。 |
| `action` | [`params.Action`](#action) | 仅限关键字。传入枚举成员，默认 `IMMEDIATE`。 |
| `submit_state` | [`params.SubmitState`](#submitstate) \| `None` | 仅限关键字。`IMMEDIATE` 使用 `None`，同组的 `DEFER` 和 `SUBMIT` 共用一个设备端状态。 |

### `UDMAOpConfig`

仅限关键字的 `op_config` 接收不可变的 `params.UDMAOpConfig(order=params.UDMAOrder.NO, fence=False)`。SIMT 仅支持默认值。
同一 PE/QP 的 SO 请求在此前的 RO/SO 请求完成后才执行，不覆盖 NO、其他 QP 或 MTE 写入。可用 `params.UDMAOrder.RO` 写数据，再用 `params.UDMAOrder.SO` 写就绪标志。
`fence` 只设置 WQE Fence 位，不能替代 `quiet`。IMMEDIATE 每条请求生成 CQE；DEFER 不生成，SUBMIT 仅最后一条生成。

### `Action`

AIV 标量区的 [`put_nbi`](#put_nbi) 和 [`get_nbi`](#get_nbi) 在 UDMA 直连模式下支持三种提交方式。

- `IMMEDIATE` 使用 256 B UB，逐条构建并提交请求。
- `DEFER` 将当前 tile 的所有分段暂存在 UB 中，空 tile 不产生请求。
- `SUBMIT` 加入当前非空 tile，在其最后一段提交整组请求并重置状态，供下一组复用。

空 tile 上的 `SUBMIT` 不产生操作。若未在非空 tile 上执行 `SUBMIT`，调用 `quiet` 或退出作用域也不会提交暂存的请求。

调用方须保证对端 PE 和 QP 有效，并为整组请求预留足够的连续 UB。每个工作队列项（WQE）占 64 B。按逐行拆分和 256 MiB 分段后的实际请求数计算，计入最后一个 tile。组内 WQE 总数须小于发送队列深度。DSL 不检查整组容量，也不会自动提交。

### `SubmitState`

在 `tla.vector()` 内创建 `params.SubmitState()`。以下示例将两次 PUT 合并提交。对 GET 使用相同流程，将两处搬运都改为 `rma.get_nbi`。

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

- 从首个 `DEFER` 到 `SUBMIT` 返回，保持搬运方向、PE、QP、事件和 UB 工作区不变。工作区须连续、按 32 B 对齐并独占。调用方须为并发组分配不同的队列、状态和事件，确保工作区互不重叠。
- 在设备循环中选择预先构造的固定参数对象，最后一个非空 tile 使用 `SUBMIT`。在阻塞式 GET/PUT、可能等待 QP 0 的自动屏障或退出作用域前提交本组。
- 提交后调用 [`quiet`](direct.md#quiet)，等待完成再读取 GET 结果或复用 PUT 源缓冲区。

### SIMT 协作

在 Ascend 950 的 SIMT 协作调用中，UDMA 使用直连模式，仅设置 `qp_idx`。各 Host 在初始化 SHMEM 前配置相同的 `qp_num`，满足 `0 <= qp_idx < qp_num <= 56`。并发驱动同一 PE 的组分别使用独立队列，SIMD 和 SIMT 也要分开。所有线程都要参与，每个驱动请求的 warp 至少有 16 个活跃 lane。

以下为 [SIMT 双卡用例](../../../python/tla_dist_dsl/tests/end_to_end/test_simt_remote_access.py) 中的调用方式。

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
    tla_dist.get_nbi_block(local_gm, symmetric_src, peer, params)
    tla_dist.quiet_block(peer, params)
```

若 GET 目的地址已缓存，读取前须使缓存失效或绕过数据缓存。AIV 标量指令消费 SIMT 结果时，先用 VECTOR→SCALAR 事件同步，再用 `tla.arch.load_bypass_dcache` 读取。PUT 的对端消费需要另行同步。

## `RDMARemoteCopyParams`

选择 GM→GM 搬运的 RDMA 队列。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `atomic_mode` | `tla.params.AtomicMode` | 仅支持默认值 `NONE`。 |
| `qp_idx` | `IndexLike` | 队列编号，默认 0。取值须小于配置的 QP 数且非负。 |
| `ub_workspace` | `Tensor \| None` | 默认 `None`。控制用 UB 的起点按 32 B 对齐。 |
| `event_id` | `int \| None` | 默认 `None`。显式指定时传入 0 至 7 的编译期整数。 |

请先按[构建指南](build.md)检查 SHMEM 在运行时选择的 RDMA 后端。提交与 [`quiet`](direct.md#quiet) 都需要 128 B UB 和事件。使用相同的 PE、QP 和后端。

## AIV 标量区 NBI 的 UB 空间与事件

| 操作 | UB workspace | 占用的事件方向 |
| --- | --- | --- |
| MTE GM→GM | 与载荷同类型，每行向上补齐到 32 B | MTE2→MTE3 |
| MTE GM↔UB | 无 | — |
| RDMA GM→GM / quiet (XSCALE) | 128 B | SCALAR→MTE3, MTE3→SCALAR |
| RDMA GM→GM / quiet (HNS_1825) | 128 B | SCALAR→MTE3, MTE3→SCALAR, MTE2→SCALAR |
| UDMA GM→GM | `IMMEDIATE` 使用 256 B，显式提交每个 WQE 使用 64 B | SCALAR→MTE3, MTE3→SCALAR |
| UDMA quiet | 无 | — |

GM→GM 和 RDMA quiet 同时传入 workspace 与编译期整数 `event_id`（0–7）。网络控制 workspace 可用 UInt8，起点须 32 B 对齐且连续容量充足。MTE GM↔UB 两项均省略。自动分配的 flag 会避开各方向上预留的事件 ID，手工分配时须自行避免冲突。

MTE GM→GM 只在内部同步 MTE2→MTE3。以 8×13 的 FP32 tile 为例，UB 至少需要 8×16×4 = 512 B。调用方在复用 UB 前等待前一次 MTE3 完成。乒乓槽使用独立事件。以下片段中的 `scratch` 为已分配的对应 UB 张量。

```python
copy_done = tla.flag("copy_done", tla.pipes.MTE3, tla.pipes.MTE2)
with tla.vector():
    params = tla_dist.params.MTERemoteCopyParams(ub_workspace=scratch, event_id=0)
    tla_dist.get_nbi(dst, src, pe, params)
    tla.set_flag(copy_done)
    tla.wait_flag(copy_done)
```

## AIV 标量区 NBI 的网络请求拆分

大块连续传输会拆为多条请求。RDMA 每条最多 `UINT32_MAX / sizeof(T)` 个完整元素，UDMA 每条最多 256 MiB。源和目的的行步长都等于实际搬运列数时，先合并为连续区间再拆分。否则按行拆分。调用方用 `quiet` 等待该 QP 上已提交的请求。

[如何等待完成并通知接收端](synchronization.md#quiet) · [参数定义](../../../python/tla_dist_dsl/catccos/tla_dist/params.py) · [分层搬运样例](../../../python/tla_dist_dsl/examples/common/comm/tile/remote_copy.py)
