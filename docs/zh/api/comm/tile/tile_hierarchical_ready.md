# TileHierarchicalReady

[English](../../../../en/api/comm/tile/tile_hierarchical_ready.md)

> [代码位置](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

发送完成通知并等待本卡接收的数据就绪，供分层通信和计算衔接时使用。

适用算子　QuantMatmul AllToAll、分层 AllToAll　·　模型类型　通用

工作区依次包含每个来源一个接收槽、每个目标一个发送槽和一个本卡汇总槽，每槽 64 字节。首次启动前对称分配工作区并清零。所有卡的 `epoch` 从 1 开始递增，比较条件为大于等于，轮次之间保留槽位内容。等待的范围见[完成通知](../../../design/synchronization.md)。

**继承关系** `TileHierarchicalReady` 是非模板类，`CopyTransport` 是 `Catccos::detail::CopyTransport` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`GetWorkspaceSize`](#getworkspacesize) | 按总卡数计算通知区字节数，包含起始对齐余量。 |
| [`TileHierarchicalReady`](#tilehierarchicalready) | 将工作区起点对齐到 64 字节，记录本卡编号和总卡数。 |
| [`Notify`](#notify) | 在数据之后发布轮次标记，通知对端本卡的分片已就绪。 |
| [`WaitAll`](#waitall) | 在本卡逐个等待所有来源的标记，再更新本卡汇总槽。 |
| [`WaitReady`](#waitready) | 等待本卡汇总槽达到指定轮次，供其他核开始消费。 |
| [`WaitSource`](#waitsource) | 只等待一个来源卡的标记，不检查其余来源。 |

## 接口说明

### `GetWorkspaceSize`

**源码** [`tile_hierarchical_ready.hpp` L37](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L37) · `Catccos::Comm::Tile`

### 功能说明

返回 `(2 × rankSize + 1) × 64 + 63` 字节，含 63 字节起始对齐余量。

### 函数原型

```cpp
static size_t GetWorkspaceSize(uint32_t rankSize);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |

### 约束说明

返回字节数，包含起始地址对齐余量。各卡按相同的 `rankSize` 申请并清零对称区。

### 调用示例

```cpp
// Host 端为本卡所有收发槽及汇总槽计算总字节数。
auto bytes = Catccos::Comm::Tile::TileHierarchicalReady::GetWorkspaceSize(rankSize);
```

### `TileHierarchicalReady`

**源码** [`tile_hierarchical_ready.hpp` L43](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L43) · `Catccos::Comm::Tile`

### 功能说明

将工作区起点对齐到 64 字节，记录本卡编号和总卡数。

### 函数原型

```cpp
TileHierarchicalReady(GM_ADDR workspace, uint32_t rankIdx, uint32_t rankSize);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `workspace` | `GM_ADDR` | 保存完成标记的共享工作区起点。 |
| `rankIdx` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |

### 约束说明

`rankIdx` 小于 `rankSize`。首次下发前清零对称工作区，连续窗口间不清零。

### 调用示例

```cpp
// 每张卡从各自的对称工作区构造就绪通知对象。
Catccos::Comm::Tile::TileHierarchicalReady ready(workspace, rankIdx, rankSize);
```

### `Notify`

**源码** [`tile_hierarchical_ready.hpp` L60](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L60) · `Catccos::Comm::Tile`

### 功能说明

在数据之后发布轮次标记，通知对端本卡的分片已就绪。

### 函数原型

```cpp
void Notify(
    uint32_t peer, CopyTransport transport, uint32_t epoch, uint32_t qpNum, __ubuf__ uint32_t* scratch,
    uint32_t eventId, __gm__ uint32_t* immutableEpoch = nullptr);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `peer` | `uint32_t` | 要通知的目标卡号。MTE 模式下填本卡卡号。 |
| `transport` | `CopyTransport` | 访问当前对端使用的链路，取 Mte、Udma 或 Rdma。 |
| `epoch` | `uint32_t` | 本次发布或等待的进度编号，同一轮的参与卡取值一致。 |
| `qpNum` | `uint32_t` | 传输本轮数据时实际使用的队列对数。多队列路径须先等待全部数据队列完成，才能由 QP 0 发出通知。 |
| `scratch` | `__ubuf__ uint32_t*` | 当前 AIV 独占的 256 字节 UB 临时区，调用前须空闲。 |
| `eventId` | `uint32_t` | 核内流水同步使用的事件编号。 |
| `immutableEpoch` | `__gm__ uint32_t* = nullptr` | 可选的对称内存地址，预先写入与 `epoch` 相等的值。单队列 RDMA 模式下，该值须保持不变直至传输完成。 |

### 约束说明

对同一目标卡，本轮全部数据和缩放因子提交后，由独占该卡队列和发送槽的 AIV 调用一次。MTE 路径仅用于本卡。若采用单个有序 RDMA 队列并传入 `immutableEpoch`，通知提交后直接返回，调用方须在复用数据和轮次值前等待 QP 0 完成。

### 调用示例

```cpp
// 负责该对端的 AIV 核在最后一次 Put 后发布本轮标记。
ready.Notify(peer, transport, epoch, qpNum, scratch, eventId);
```

### `WaitAll`

**源码** [`tile_hierarchical_ready.hpp` L104](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L104) · `Catccos::Comm::Tile`

### 功能说明

在本卡逐个等待所有来源的标记，再更新本卡汇总槽。

### 函数原型

```cpp
void WaitAll(uint32_t epoch);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `epoch` | `uint32_t` | 本次发布或等待的进度编号，同一轮的参与卡取值一致。 |

### 约束说明

每张卡只由一个协调核按轮次递增调用。所有来源都须给本卡发通知，包括本卡自身。

### 调用示例

```cpp
// 协调核收齐各来源的通知，再更新本卡汇总槽。
if (aivIdx == 0) {
    ready.WaitAll(epoch);
}
```

### `WaitReady`

**源码** [`tile_hierarchical_ready.hpp` L115](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L115) · `Catccos::Comm::Tile`

### 功能说明

等待本卡汇总槽达到指定轮次，供其他核开始消费。

### 函数原型

```cpp
void WaitReady(uint32_t epoch) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `epoch` | `uint32_t` | 本次发布或等待的进度编号，同一轮的参与卡取值一致。 |

### 约束说明

依赖本卡某个核执行 `WaitAll(epoch)`。只确认本卡输入已就绪，不保证其他卡也收齐。

### 调用示例

```cpp
// 本卡的计算核开始读取整个窗口之前等待汇总槽。
ready.WaitReady(epoch);
```

### `WaitSource`

**源码** [`tile_hierarchical_ready.hpp` L124](../../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp#L124) · `Catccos::Comm::Tile`

### 功能说明

只等待一个来源卡的标记，不检查其余来源。

### 函数原型

```cpp
void WaitSource(uint32_t source, uint32_t epoch) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `source` | `uint32_t` | 要等待的来源卡号。 |
| `epoch` | `uint32_t` | 本次发布或等待的进度编号，同一轮的参与卡取值一致。 |

### 约束说明

`source` 必须在通信域内。若本卡数据未发布通知，应跳过该来源。此操作不更新汇总槽。

### 调用示例

```cpp
// 计算只依赖某一来源的数据时，可单独等待该卡。
ready.WaitSource(source, epoch);
```

## 综合示例

```cpp
// 分层 AllToAll 已向 peer 提交数据。负责该 peer 的核发布通知。
ready.Notify(peer, transport, epoch, qpNum, scratch, eventId);
// 本卡由一个核汇总，其他需要消费结果的核等汇总槽。
if (aivIdx == 0) {
    ready.WaitAll(epoch);
} else {
    ready.WaitReady(epoch);
}
```

## 样例与源码

- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README.md) · [`ascend950_hierarchical_alltoall_host.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_host.h)
