# Python DSL API 速查

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [English](../../en/dsl/api.md)

在 Ascend 950 的 AIV kernel 或 MIX kernel 的 AIV 侧调用下表中的设备接口。点击 API 名称查看函数原型、参数类型、返回值和使用限制。

```python
from catccos import tla_dist
from catlass import tla
```

- **调用范围**　AIV 标量区指 `tla.vector()` 中位于 `tla.vec.func` 外的代码。SIMT 指其内嵌的 `tla.vec.func(mode="simt", ...)`。warp 或 block 表示协作搬运的线程范围。
- **调用方式**　设备函数由 `tla_dist` 及对应子模块导出，搬运参数类见 [`params`](rma.md#remotecopyparams)。
- **索引类型**　`IndexLike` 接受 Python `int`、整数类型的 `Numeric` 或 MLIR 整数及索引值。PE 是 SHMEM 的处理单元，`pe` 是它的全局 rank。`team` 是 SHMEM 创建的组句柄。设备端按 32 位整数接收二者。

[快速上手](quickstart.md) · [Host 初始化与编译](host.md) · [同步示例](synchronization.md) · [端到端测试](../../../python/tla_dist_dsl/tests/end_to_end/README.md)

Host 侧用 [`compile`](host.md#compile) 编译通信 kernel，用 [SHMEM Python 接口](host.md) 初始化通信并分配对称内存。

## amo - 原子操作

`amo` 未单独导出函数。数据累加由 `rma` 的搬运参数控制，信号累加由 `direct` 提供。

| API | 功能 | 调用范围 |
| --- | --- | --- |
| [`signal_op`](direct.md#signal_op) | 传入 [`SIGNAL_ADD`](amo.md#signal_add)，累加指定 PE 上的 Int32 标志。 | AIV 标量区 |
| [`atomic_mode`](amo.md#atomic_mode) | 在 `MTERemoteCopyParams` 中设置累加模式，使用 `get_nbi` 或 `put_nbi` 将 FP32 数据累加到 GM 目的张量。 | AIV 标量区 · MTE |

## collective - 集合同步

| API | 功能 | 调用范围 |
| --- | --- | --- |
| [`sync`](collective.md#sync) | 等待指定 team 的成员到达同步点。 | AIV 标量区 |
| [`sync_all`](collective.md#sync_all) | 等待 WORLD 全部成员到达同步点。 | AIV 标量区 |
| [`barrier`](collective.md#barrier) | 先等待所选后端的通信完成，再让指定 team 的成员会合。 | AIV 标量区 |
| [`barrier_all`](collective.md#barrier_all) | 先等待所选后端的通信完成，再让 WORLD 全部成员会合。 | AIV 标量区 |

## direct - PE 查询、队列完成与信号

| API | 功能 | 调用范围 |
| --- | --- | --- |
| [`my_pe`](direct.md#my_pe) | 查询当前 PE 在 WORLD 中的编号。 | AIV 标量区、SIMT |
| [`n_pes`](direct.md#n_pes) | 查询 WORLD 的 PE 数量。 | AIV 标量区、SIMT |
| [`team_my_pe`](direct.md#team_my_pe) | 查询当前 PE 在指定 team 中的编号。 | AIV 标量区、SIMT |
| [`team_n_pes`](direct.md#team_n_pes) | 查询指定 team 的 PE 数量。 | AIV 标量区、SIMT |
| [`has_credit`](direct.md#has_credit) | 非阻塞查询 UDMA 发送队列的可用容量。 | AIV 标量区、SIMT |
| [`quiet`](direct.md#quiet) | 等待发往指定 PE 的 UDMA 或 RDMA 队列完成已提交的请求。 | AIV 标量区 |
| [`quiet_warp`](direct.md#quiet_warp) | 等待 warp 协作提交的 UDMA 请求完成。 | SIMT warp |
| [`quiet_block`](direct.md#quiet_block) | 等待 block 协作提交的 UDMA 请求完成。 | SIMT block |
| [`signal_op`](direct.md#signal_op) | 更新指定 PE 上的 Int32 信号字。 | AIV 标量区 |
| [`signal_wait`](direct.md#signal_wait) | 等待本地 Int32 信号满足条件并返回观测值。 | AIV 标量区 |
| [`wait_op`](direct.md#wait_op) | 等待本地首元素满足指定的比较条件。 | AIV 标量区 |
| [`wait`](direct.md#wait) | 等待本地首元素与给定值不相等。 | AIV 标量区 |
| [`SignalOp`](direct.md#signalop) | `SIGNAL_SET` 覆盖信号，`SIGNAL_ADD` 累加信号。 | 枚举 |
| [`ComparisonType`](direct.md#comparisontype) | 选择 `CMP_EQ`、`CMP_NE`、`CMP_GT`、`CMP_GE`、`CMP_LT` 或 `CMP_LE`。 | 枚举 |

## mem - 对称内存地址转换

| API | 功能 | 调用范围 |
| --- | --- | --- |
| [`shmem_ptr`](mem.md#shmem_ptr) | 将本地对称 GM 指针转换为指定 PE 的对应地址。 | AIV 标量区、SIMT |

## rma - 单边远端读写

| API | 功能 | 调用范围 |
| --- | --- | --- |
| [`p`](rma.md#p) | 向指定 PE 直接写入一个标量。 | AIV 标量区、SIMT |
| [`g`](rma.md#g) | 从指定 PE 直接读取一个标量。 | AIV 标量区、SIMT |
| [`put`](rma.md#put) | 将本地连续数据阻塞写入对端。 | AIV 标量区、SIMT |
| [`get`](rma.md#get) | 阻塞读取对端连续数据到本地。 | AIV 标量区、SIMT |
| [`put_nbi`](rma.md#put_nbi) | 非阻塞写入对端。AIV 标量区必传 `params`，SIMT 单线程省略。 | AIV 标量区、SIMT |
| [`get_nbi`](rma.md#get_nbi) | 非阻塞读取对端。AIV 标量区必传 `params`，SIMT 单线程省略。 | AIV 标量区、SIMT |
| [`put_warp`](rma.md#put_warp) | warp 协作通过 MTE 阻塞写入对端。 | SIMT warp |
| [`get_warp`](rma.md#get_warp) | warp 协作通过 MTE 阻塞读取对端数据。 | SIMT warp |
| [`put_block`](rma.md#put_block) | block 协作通过 MTE 阻塞写入对端。 | SIMT block |
| [`get_block`](rma.md#get_block) | block 协作通过 MTE 阻塞读取对端数据。 | SIMT block |
| [`put_nbi_warp`](rma.md#put_nbi_warp) | warp 协作通过 MTE 或 UDMA 非阻塞写入对端。 | SIMT warp |
| [`get_nbi_warp`](rma.md#get_nbi_warp) | warp 协作通过 MTE 或 UDMA 非阻塞读取对端数据。 | SIMT warp |
| [`put_nbi_block`](rma.md#put_nbi_block) | block 协作通过 MTE 或 UDMA 非阻塞写入对端。 | SIMT block |
| [`get_nbi_block`](rma.md#get_nbi_block) | block 协作通过 MTE 或 UDMA 非阻塞读取对端数据。 | SIMT block |
| [`RemoteCopyParams`](rma.md#remotecopyparams) | 搬运参数基类，按通信引擎选用具体参数类。 | 参数类 |
| [`MTERemoteCopyParams`](rma.md#mteremotecopyparams) | 指定 MTE 搬运的中转空间、事件和写入方式。 | AIV 标量区、SIMT 协作 |
| [`UDMARemoteCopyParams`](rma.md#udmaremotecopyparams) | 选择 GM→GM 搬运的 UDMA 队列。 | AIV 标量区、SIMT 协作 |
| [`params.Action`](rma.md#action) | 设置 UDMA 直连请求的提交时机。 | AIV 标量区 |
| [`params.UDMAOpConfig`](rma.md#udmaopconfig) | 配置 UDMA 排序与 Fence 位。 | AIV 标量区 |
| [`params.SubmitState`](rma.md#submitstate) | 在同组 UDMA 请求间共享设备端状态。 | AIV 标量区 |
| [`RDMARemoteCopyParams`](rma.md#rdmaremotecopyparams) | 选择 GM→GM 搬运的 RDMA 队列。 | AIV 标量区 |
