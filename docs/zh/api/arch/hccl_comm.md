# HcclComm

[English](../../../en/api/arch/hccl_comm.md)

> [代码位置](../../../../include/catccos/arch/hccl_comm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

根据 MC² 配置访问通信区，提供卡号查询和跨卡同步。

适用算子　可切换后端的 AllGather MatMul　·　模型类型　通用

**继承关系** `HcclComm<MAX_RANK_NUM_>` 是类模板，无显式基类。模板参数限定可保存的卡地址数量，`Params` 提供本次通信配置。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`StoreElement`](#storeelement) | 将一个值写到 GM 指定地址。 |
| [`LoadElement`](#loadelement) | 读取一个 GM 元素，供同步标记检查使用。 |
| [`Dcci`](#dcci) | 刷新指定地址对应的缓存行。 |
| [`WaitUntilEqualForBarrier`](#waituntilequalforbarrier) | 轮询同步标记，读到 `cmpVal` 或 `cmpVal + 1` 时返回读数。后者表示对端已进入下一轮同步。 |
| [`HcclComm`](#hcclcomm) | 用给定参数初始化 HCCL 后端。 |
| [`Init`](#init) | 初始化当前通信后端，绑定通信窗口和卡组信息。 |
| [`CrossRankSync`](#crossranksync) | 在各卡通信窗口尾部交换同步计数，等待其他卡到达同步点。 |
| [`GetPeerMem`](#getpeermem) | 不传卡号取本卡通信窗口，传卡号取指定卡的窗口。 |
| [`GetRankIdx`](#getrankidx) | 读取本卡在通信组中的编号，从 0 开始。 |
| [`GetRankSize`](#getranksize) | 读取通信组总卡数。 |

## 模板参数

### [`HcclComm`](../../../../include/catccos/arch/hccl_comm.hpp#L67)

```cpp
template <int32_t MAX_RANK_NUM_>
class HcclComm;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `MAX_RANK_NUM_` | `int32_t` | 通信域支持的最大卡数，决定地址表或槽位容量。 |

## 运行参数

### [`Params`](../../../../include/catccos/arch/hccl_comm.hpp#L72)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `mc2InitTiling` | `GM_ADDR` | MC² 初始化参数地址，传给 `hccl_.Init`。 |
| `mc2CcTiling` | `GM_ADDR` | 可选的集合通信参数地址。非空时调用 `hccl_.SetCcTiling`。 |
| `segmentSize` | `uint64_t` | 每卡通信窗口的字节数。调用 `CrossRankSync` 时，需为同步标记预留窗口末尾 1 MiB。 |

## 接口说明

### `StoreElement`

**源码** [`hccl_comm.hpp` L23](../../../../include/catccos/arch/hccl_comm.hpp#L23)

### 功能说明

将一个值写到 GM 指定地址。

### 函数原型

```cpp
template <typename T>
CATLASS_DEVICE void StoreElement(__gm__ T* addr, T val);
```

### 参数说明

`T` 为写入值和 GM 地址指向的元素类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `addr` | `__gm__ T*` | 指向 GM 中被读写或检查的元素。 |
| `val` | `T` | 写入指定 GM 地址的值。 |

### 约束说明

写入地址须与 `T` 的宽度及对齐匹配。跨卡发布标记时还需处理缓存一致性。

### 调用示例

```cpp
// 在屏障循环中写入当前轮次。
Catccos::Arch::StoreElement(syncRemote, count);
```

### `LoadElement`

**源码** [`hccl_comm.hpp` L29](../../../../include/catccos/arch/hccl_comm.hpp#L29)

### 功能说明

读取一个 GM 元素，供同步标记检查使用。

### 函数原型

```cpp
template <typename T>
CATLASS_DEVICE T LoadElement(__gm__ T* cache);
```

### 参数说明

`T` 为 GM 地址指向的元素类型，也是返回值类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `cache` | `__gm__ T*` | 待读取的 GM 元素地址。 |

### 约束说明

读取单个 `T`。轮询对端更新的标记时，读前应按需清理缓存。

### 调用示例

```cpp
// 读出本卡的屏障轮次。
auto count = Catccos::Arch::LoadElement(syncBase);
```

### `Dcci`

**源码** [`hccl_comm.hpp` L35](../../../../include/catccos/arch/hccl_comm.hpp#L35)

### 功能说明

刷新指定地址对应的缓存行。

### 函数原型

```cpp
CATLASS_DEVICE void Dcci(__gm__ uint8_t* addr);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `addr` | `__gm__ uint8_t*` | 指向 GM 中被读写或检查的元素。 |

### 约束说明

只清理并失效该地址所在的缓存行，不能代替所有核或所有卡的会合。

### 调用示例

```cpp
// 将写入的进度标记更新到 GM。
Catccos::Arch::Dcci(reinterpret_cast<__gm__ uint8_t*>(syncRemote));
```

### `WaitUntilEqualForBarrier`

**源码** [`hccl_comm.hpp` L48](../../../../include/catccos/arch/hccl_comm.hpp#L48)

### 功能说明

轮询同步标记，读到 `cmpVal` 或 `cmpVal + 1` 时返回读数。后者表示对端已进入下一轮同步。

### 函数原型

```cpp
CATLASS_DEVICE int32_t WaitUntilEqualForBarrier(__gm__ int32_t* sigAddr, int32_t cmpVal);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `sigAddr` | `__gm__ int32_t*` | 存放同步计数的 GM 地址。 |
| `cmpVal` | `int32_t` | 本轮同步的目标计数。 |

### 约束说明

只接受目标值或目标值加一。生产者跳过这两个值时会一直等待。

### 调用示例

```cpp
// 确认对应来源卡已进入本轮或下一轮屏障。
auto seen = Catccos::Arch::WaitUntilEqualForBarrier(syncCheck, count);
```

### `HcclComm`

**源码** [`hccl_comm.hpp` L90](../../../../include/catccos/arch/hccl_comm.hpp#L90)

### 功能说明

用给定参数初始化 HCCL 后端。

### 函数原型

```cpp
CATLASS_DEVICE HcclComm(Params const& params);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params` | `Params const&` | 调用方传入该后端的 `Params` 对象，包含本地地址、对称区基址、rank 信息和本次通信形状。 |

### 约束说明

Host 须先准备 MC² 上下文和初始化切分。实际卡数不能超过 `MAX_RANK_NUM_`。

### 调用示例

```cpp
// 用已准备的 MC² 参数创建可容纳 8 张卡的后端。
Catccos::Arch::HcclComm<8> comm(params);
```

### `Init`

**源码** [`hccl_comm.hpp` L93](../../../../include/catccos/arch/hccl_comm.hpp#L93)

### 功能说明

初始化当前通信后端，绑定通信窗口和卡组信息。

### 函数原型

```cpp
CATLASS_DEVICE void Init(Params const& params);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params` | `Params const&` | 调用方传入该后端的 `Params` 对象，包含本地地址、对称区基址、rank 信息和本次通信形状。 |

### 约束说明

Host 须先准备 MC² 上下文和初始化切分。实际卡数不能超过 `MAX_RANK_NUM_`。

### 调用示例

```cpp
// 为本轮 AllGather 配置通信对象。
comm.Init(params);
```

### `CrossRankSync`

**源码** [`hccl_comm.hpp` L111](../../../../include/catccos/arch/hccl_comm.hpp#L111)

### 功能说明

在各卡通信窗口尾部交换同步计数，等待其他卡到达同步点。

### 函数原型

```cpp
CATLASS_DEVICE void CrossRankSync();
```

### 参数说明

无显式参数。

### 约束说明

每卡在通信分段末尾预留 1 MiB 给标记。各卡按相同顺序进入，不能把标记区用作数据区。

### 调用示例

```cpp
// 各卡在切换通信阶段前交换进度。
comm.CrossRankSync();
```

### `GetPeerMem`

**源码** [`hccl_comm.hpp` L134](../../../../include/catccos/arch/hccl_comm.hpp#L134) · [L137](../../../../include/catccos/arch/hccl_comm.hpp#L137)

### 功能说明

不传卡号取本卡通信窗口，传卡号取指定卡的窗口。

### 函数原型

```cpp
CATLASS_DEVICE auto GetPeerMem() const;
CATLASS_DEVICE auto GetPeerMem(int32_t rankId) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankId` | `int32_t` | 要查询通信窗口的卡号，从 0 开始。 |

### 约束说明

先初始化后端并保证 `0 ≤ rankId < GetRankSize()`。

### 调用示例

```cpp
// 取卡 1 对应窗口的起始地址，供搬运块使用。
auto peerBase = comm.GetPeerMem(1);
```

### `GetRankIdx`

**源码** [`hccl_comm.hpp` L140](../../../../include/catccos/arch/hccl_comm.hpp#L140)

### 功能说明

读取本卡在通信组中的编号，从 0 开始。

### 函数原型

```cpp
CATLASS_DEVICE auto GetRankIdx() const;
```

### 参数说明

无显式参数。

### 约束说明

须先调用 `Init` 读取 HCCL 上下文。

### 调用示例

```cpp
// 为当前卡选择通信块的起始位置。
auto rank = comm.GetRankIdx();
```

### `GetRankSize`

**源码** [`hccl_comm.hpp` L143](../../../../include/catccos/arch/hccl_comm.hpp#L143)

### 功能说明

读取通信组总卡数。

### 函数原型

```cpp
CATLASS_DEVICE auto GetRankSize() const;
```

### 参数说明

无显式参数。

### 约束说明

须先调用 `Init`，返回本通信域的实际卡数。

### 调用示例

```cpp
// 以参与卡数作为对端遍历上界。
auto ranks = comm.GetRankSize();
```

## 样例与源码

- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)
