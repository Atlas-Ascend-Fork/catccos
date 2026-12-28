# Ascend950HcommComm

[English](../../../en/api/arch/ascend950_hcomm_comm.md)

> [代码位置](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

初始化 HCOMM 并执行 FP16 AllGather。该封装的 CrossRankSync 为空函数。

适用算子　可切换后端的 AllGather MatMul　·　模型类型　通用

`GetPeerMem` 返回本卡工作区。需要等 AllGather 完成时检查 `AllGather` 的返回值，`CrossRankSync` 在此后端没有同步操作。

**继承关系** `Ascend950HcommComm<TilingData_>` 是类模板，无显式基类。`TilingData_` 对应 Host 传入的切分结构，`Params` 保存其地址及通信配置。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`Init`](#init) | 保存工作区和总卡数。AIV 调用 HCCL 初始化通信，设置切分参数失败时返回 `false`。 |
| [`AllGather`](#allgather) | 按卡号顺序聚集各卡的 FP16 输入。提交或等待失败时返回 false。 |
| [`Finalize`](#finalize) | 先执行核间同步，再结束本次 HCOMM 通信。 |
| [`CrossRankSync`](#crossranksync) | 空实现，仅用于统一后端调用形式。 |
| [`GetPeerMem`](#getpeermem) | 返回本卡工作区基址，传入的卡号不参与寻址。 |
| [`GetRankIdx`](#getrankidx) | 固定返回 0。该后端直接按卡号顺序接收 AllGather 结果，无需查询本卡编号。 |
| [`GetRankSize`](#getranksize) | 读取通信组总卡数。 |

## 模板参数

### [`Ascend950HcommComm`](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L27)

```cpp
template <class TilingData_>
class Ascend950HcommComm;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `TilingData_` | `class` | 后端在 Host 侧生成的切分和通信配置类型。 |

## 运行参数

### [`Params`](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L33)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tilingData` | `TilingData*` | Host 生成的通信和分块配置信息地址。 |
| `ccTilingOffset` | `uint64_t` | 通信配置在切分数据内的字节偏移。 |
| `workspace` | `GM_ADDR` | 传给 HCOMM 的工作区首地址。 |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |

## 接口说明

### `Init`

**源码** [`ascend950_hcomm_comm.hpp` L52](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L52)

### 功能说明

保存工作区和总卡数。AIV 调用 HCCL 初始化通信，设置切分参数失败时返回 `false`。

### 函数原型

```cpp
CATLASS_DEVICE bool Init(Params const& params);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params` | `Params const&` | 调用方传入该后端的 `Params` 对象，包含本地地址、对称区基址、rank 信息和本次通信形状。 |

### 约束说明

`tilingData` 和 `ccTilingOffset` 须来自同一份 Host 切分结果。仅 AIV 初始化 HCOMM，返回 `false` 时应停止本次聚集。

### 调用示例

```cpp
// 为本轮 AllGather 配置通信对象。
bool ok = comm.Init(params);
```

### `AllGather`

**源码** [`ascend950_hcomm_comm.hpp` L79](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L79)

### 功能说明

按卡号顺序聚集各卡的 FP16 输入。提交或等待失败时返回 false。

### 函数原型

```cpp
CATLASS_DEVICE bool AllGather(
    GM_ADDR sendBuffer, GM_ADDR recvBuffer, uint64_t sendCount, uint64_t strideCount);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `sendBuffer` | `GM_ADDR` | 本卡待发送的 FP16 输入起始地址。 |
| `recvBuffer` | `GM_ADDR` | 本卡按来源卡号存放聚集结果的接收区起始地址。 |
| `sendCount` | `uint64_t` | 本卡参与本次聚集的 FP16 元素个数。 |
| `strideCount` | `uint64_t` | 不同来源分片在接收区的起点间距，以元素计。 |

### 约束说明

各卡按相同顺序提交 FP16 输入。`sendCount` 按元素计，接收区须容纳各卡按 `strideCount` 排列的结果。

### 调用示例

```cpp
// 等待本轮聚集，成功后再读取接收区。
bool ready = comm.AllGather(sendBuffer, recvBuffer, sendCount, strideCount);
```

### `Finalize`

**源码** [`ascend950_hcomm_comm.hpp` L118](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L118)

### 功能说明

先执行核间同步，再结束本次 HCOMM 通信。

### 函数原型

```cpp
CATLASS_DEVICE void Finalize();
```

### 参数说明

无显式参数。

### 约束说明

内部包含卡内同步，参与核须走到同一结束点。结束后不得继续提交聚集请求。

### 调用示例

```cpp
// 处理完最后一轮 AllGather 后结束通信。
comm.Finalize();
```

### `CrossRankSync`

**源码** [`ascend950_hcomm_comm.hpp` L131](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L131)

### 功能说明

空实现，仅用于统一后端调用形式。

### 函数原型

```cpp
CATLASS_DEVICE void CrossRankSync();
```

### 参数说明

无显式参数。

### 约束说明

此重载没有同步效果。判断聚集是否完成应检查 `AllGather` 的返回值。

### 调用示例

```cpp
// 后端统一调用点。在 HCOMM 实现中此调用为空。
comm.CrossRankSync();
```

### `GetPeerMem`

**源码** [`ascend950_hcomm_comm.hpp` L137](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L137) · [L140](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L140)

### 功能说明

返回本卡工作区基址，传入的卡号不参与寻址。

### 函数原型

```cpp
CATLASS_DEVICE auto GetPeerMem() const;
CATLASS_DEVICE auto GetPeerMem(int32_t) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| （未使用） | `int32_t` | 为兼容其他后端保留的卡号参数。传入任意值均返回本卡工作区基址。 |

### 约束说明

此封装只有本卡工作区，带卡号的重载也忽略该参数。

### 调用示例

```cpp
// 取接收聚集结果的本卡工作区。
auto base = comm.GetPeerMem();
```

### `GetRankIdx`

**源码** [`ascend950_hcomm_comm.hpp` L143](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L143)

### 功能说明

固定返回 0。该后端直接按卡号顺序接收 AllGather 结果，无需查询本卡编号。

### 函数原型

```cpp
CATLASS_DEVICE uint32_t GetRankIdx() const;
```

### 参数说明

无显式参数。

### 约束说明

该实现固定返回 0，不能据此判断当前进程所在的真实卡号。

### 调用示例

```cpp
// 读取接口占位值，聚集结果仍按卡号有序存放。
auto rank = comm.GetRankIdx();
```

### `GetRankSize`

**源码** [`ascend950_hcomm_comm.hpp` L151](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L151)

### 功能说明

读取通信组总卡数。

### 函数原型

```cpp
CATLASS_DEVICE uint32_t GetRankSize() const;
```

### 参数说明

无显式参数。

### 约束说明

须先初始化本后端。返回值来自传入的 `Params::rankSize`。

### 调用示例

```cpp
// 以参与卡数作为对端遍历上界。
auto ranks = comm.GetRankSize();
```

## 样例与源码

- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)
