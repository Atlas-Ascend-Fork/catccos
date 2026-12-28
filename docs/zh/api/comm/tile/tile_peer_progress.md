# TilePeerProgress

[English](../../../../en/api/comm/tile/tile_peer_progress.md)

> [代码位置](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Tile 层模板，按块数或轮次跟踪各卡的通信进度。

适用算子　AllToAllV Grouped MatMul 及反向组合　·　模型类型　MoE

`RemoteAtomic` 在对端累加一个总计数，`LocalPublish` 在本卡逐对端记录进度，由对端读取。前者要求链路支持远端原子操作。每个槽占用 64 字节。远端原子模式需 1 个槽，本地发布模式每个对端各需 1 个槽。

按块统计时，先确认相应 Put 完成再调用 `AddBlock`。按轮次统计时，先确认本轮从同一来源发出的 Get 请求全部完成，再调用 `FinishRound`。两种计数方式不能混用。

**继承关系** `TilePeerProgress` 是类模板。`Mode` 使用枚举 `PeerProgressMode`，`MaxRanks` 确定槽位和本核计数数组的容量。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`TilePeerProgress`](#tilepeerprogress) | 绑定共享进度槽与本卡编号，后续通过该对象发布或等待进度。 |
| [`Reset`](#reset) | 初始化屏障前由同步核清零本卡进度槽。该方法不清零对象内累计的预期计数。 |
| [`AddBlock`](#addblock) | 完成一个搬运块后，把对应进度计数加一。 |
| [`FinishRound`](#finishround) | 发布整轮完成。远端原子模式累加一次，本地发布模式写入轮次。 |
| [`ExpectBlocks`](#expectblocks) | 累加该来源的预期块数。本地发布模式在这里等待对端进度。 |
| [`ExpectRound`](#expectround) | 记录本轮预期进度。本地发布模式在这里等待对端轮次。 |
| [`WaitTotal`](#waittotal) | 远端原子模式等待本卡总计数达到预期值。本地发布模式无需再等。 |

## 模板参数

```cpp
template <PeerProgressMode Mode, uint32_t MaxRanks>
class TilePeerProgress;
```

### [`TilePeerProgress`](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L26)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `Mode` | `PeerProgressMode` | RemoteAtomic 累加远端总数，LocalPublish 在本卡逐对端记录进度。 |
| `MaxRanks` | `uint32_t` | 通信域支持的最大卡数，决定地址表或槽位容量。 |

## 接口说明

### `TilePeerProgress`

**源码** [`tile_peer_progress.hpp` L34](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L34) · `Catccos::Comm::Tile`

### 功能说明

绑定共享进度槽与本卡编号，后续通过该对象发布或等待进度。

### 函数原型

```cpp
TilePeerProgress(GM_ADDR slots, uint32_t rank);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `slots` | `GM_ADDR` | 保存完成标记的共享工作区起点。 |
| `rank` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |

### 约束说明

`MaxRanks` 须覆盖实际卡数。每槽 64 字节。远端累加只需 1 槽，本地发布须按对端划分槽位。

### 调用示例

```cpp
// 链路不支持远端原子操作时，改由各卡在本卡发布进度。
using namespace Catccos::Comm::Tile;
TilePeerProgress<PeerProgressMode::LocalPublish, 32> progress(slots, rank);
```

### `Reset`

**源码** [`tile_peer_progress.hpp` L38](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L38) · `Catccos::Comm::Tile`

### 功能说明

初始化屏障前由同步核清零本卡进度槽。该方法不清零对象内累计的预期计数。

### 函数原型

```cpp
void Reset(uint32_t rankSize) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |

### 约束说明

只由本卡同步核在初始化屏障前调用。新一轮任务若要重新统计预期数，还需重新构造对象。

### 调用示例

```cpp
// 初始化后、开始第一批通信前，先清零本卡槽。
progress.Reset(rankSize);
```

### `AddBlock`

**源码** [`tile_peer_progress.hpp` L48](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L48) · `Catccos::Comm::Tile`

### 功能说明

完成一个搬运块后，把对应进度计数加一。

### 函数原型

```cpp
void AddBlock(uint32_t peer) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `peer` | `uint32_t` | 本次 Put 块写入的目标卡号。 |

### 约束说明

每个 Put 块完成后调用一次。先由调用方确认写入完成，再更新计数。

### 调用示例

```cpp
// AllToAllV Grouped MatMul 发布又一个已写入的块。
progress.AddBlock(peer);
```

### `FinishRound`

**源码** [`tile_peer_progress.hpp` L59](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L59) · `Catccos::Comm::Tile`

### 功能说明

发布整轮完成。远端原子模式累加一次，本地发布模式写入轮次。

### 函数原型

```cpp
void FinishRound(uint32_t peer, int32_t epoch) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `peer` | `uint32_t` | 当前轮次的 Get 来源卡号。 |
| `epoch` | `int32_t` | 本次发布或等待的进度编号，同一轮的参与卡取值一致。 |

### 约束说明

一个 AIV 核负责该来源的全部 Get，确认本轮都已完成后才调用。不能和按块计数混用。

### 调用示例

```cpp
// Grouped MatMul AllToAllV 读完该来源本轮的所有块。
progress.FinishRound(peer, commIdx + 1);
```

### `ExpectBlocks`

**源码** [`tile_peer_progress.hpp` L71](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L71) · `Catccos::Comm::Tile`

### 功能说明

累加该来源的预期块数。本地发布模式在这里等待对端进度。

### 函数原型

```cpp
void ExpectBlocks(uint32_t peer, uint32_t blocks);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `peer` | `uint32_t` | 本卡期望收到数据的来源卡号。 |
| `blocks` | `uint32_t` | 当前来源新增的预期块数。 |

### 约束说明

`blocks` 传本轮新增加的块数。本地发布模式按来源等待，远端原子模式还须在遍历后调用 `WaitTotal`。

### 调用示例

```cpp
// 按调度器给出的本轮接收块数登记等待目标。
progress.ExpectBlocks(peer, scheduler.GetReceiveBlocks(commIdx, peer));
```

### `ExpectRound`

**源码** [`tile_peer_progress.hpp` L82](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L82) · `Catccos::Comm::Tile`

### 功能说明

记录本轮预期进度。本地发布模式在这里等待对端轮次。

### 函数原型

```cpp
void ExpectRound(uint32_t peer, int32_t epoch);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `peer` | `uint32_t` | 应从本卡取走数据的对端卡号。 |
| `epoch` | `int32_t` | 本次发布或等待的进度编号，同一轮的参与卡取值一致。 |

### 约束说明

与 `FinishRound` 配对，轮次从 1 递增。每个参与的对端每轮登记一次。

### 调用示例

```cpp
// 检查对端是否已取走本卡这一轮的数据。
progress.ExpectRound(peer, commIdx + 1);
```

### `WaitTotal`

**源码** [`tile_peer_progress.hpp` L92](../../../../../include/catccos/comm/tile/tile_peer_progress.hpp#L92) · `Catccos::Comm::Tile`

### 功能说明

远端原子模式等待本卡总计数达到预期值。本地发布模式无需再等。

### 函数原型

```cpp
void WaitTotal() const;
```

### 参数说明

无显式参数。

### 约束说明

遍历完各个对端后调用。远端累加需要保证下一轮不能提前贡献计数。

### 调用示例

```cpp
// 完成各来源的预期计数登记后，等本卡总计数达标。
progress.WaitTotal();
```

引用此文件　[AllToAllV Grouped MatMul](../../dgemm/kernel/ascend950_alltoallv_grouped_matmul.md) · [Grouped MatMul AllToAllV（TLA）](../../dgemm/kernel/grouped_matmul_alltoallv_tla.md)
