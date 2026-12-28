# ShmemComm

[English](../../../en/api/arch/shmem_comm.md)

> [代码位置](../../../../include/catccos/arch/shmem_comm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

从对称内存指针定位各卡地址，封装卡号查询和跨卡同步。

适用算子　可切换后端的 AllGather MatMul　·　模型类型　通用

**继承关系** `ShmemComm` 是普通类，无模板参数和显式基类。它保存 `Params` 中的对称内存指针，通信组由 SHMEM 管理。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`ShmemComm`](#shmemcomm) | 构造 SHMEM 后端对象，保存本卡对称内存基址。 |
| [`Init`](#init) | 更新当前对象保存的对称内存基址。 |
| [`CrossRankSync`](#crossranksync) | 调用 `aclshmemx_barrier_all_vec()`，等待所有卡到达同步点。 |
| [`GetPeerMem`](#getpeermem) | 无参数时返回本卡对称内存基址。指定卡号时，通过 `shmem_ptr` 获取该卡的对应地址。 |
| [`GetRankIdx`](#getrankidx) | 读取本卡在通信组中的编号，从 0 开始。 |
| [`GetRankSize`](#getranksize) | 读取通信组总卡数。 |

## 运行参数

### [`Params`](../../../../include/catccos/arch/shmem_comm.hpp#L23)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ptrSymmetric` | `GM_ADDR` | 当前卡的对称内存基址。 |

## 接口说明

### `ShmemComm`

**源码** [`shmem_comm.hpp` L37](../../../../include/catccos/arch/shmem_comm.hpp#L37)

### 功能说明

构造 SHMEM 后端对象，保存本卡对称内存基址。

### 函数原型

```cpp
CATLASS_DEVICE ShmemComm(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 调用方传入该后端的 `Params` 对象，包含本地地址、对称区基址、rank 信息和本次通信形状。 |

### 约束说明

`ptrSymmetric` 须指向本次 SHMEM 通信域中已分配的对称区域。

### 调用示例

```cpp
// 把本卡对称区交给 AllGather 的 SHMEM 后端。
Catccos::Arch::ShmemComm comm(params);
```

### `Init`

**源码** [`shmem_comm.hpp` L40](../../../../include/catccos/arch/shmem_comm.hpp#L40)

### 功能说明

更新当前对象保存的对称内存基址。

### 函数原型

```cpp
CATLASS_DEVICE void Init(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 调用方传入该后端的 `Params` 对象，包含本地地址、对称区基址、rank 信息和本次通信形状。 |

### 约束说明

`ptrSymmetric` 须指向本次 SHMEM 通信域中已分配的对称区域。

### 调用示例

```cpp
// 为本轮 AllGather 配置通信对象。
comm.Init(params);
```

### `CrossRankSync`

**源码** [`shmem_comm.hpp` L43](../../../../include/catccos/arch/shmem_comm.hpp#L43)

### 功能说明

调用 `aclshmemx_barrier_all_vec()`，等待所有卡到达同步点。

### 函数原型

```cpp
CATLASS_DEVICE void CrossRankSync();
```

### 参数说明

无显式参数。

### 约束说明

所有参与卡须按相同顺序进入 SHMEM 屏障。

### 调用示例

```cpp
// 各卡在切换通信阶段前交换进度。
comm.CrossRankSync();
```

### `GetPeerMem`

**源码** [`shmem_comm.hpp` L46](../../../../include/catccos/arch/shmem_comm.hpp#L46) · [L49](../../../../include/catccos/arch/shmem_comm.hpp#L49)

### 功能说明

无参数时返回本卡对称内存基址。指定卡号时，通过 `shmem_ptr` 获取该卡的对应地址。

### 函数原型

```cpp
CATLASS_DEVICE auto GetPeerMem() const;
CATLASS_DEVICE auto GetPeerMem(int32_t rankId) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankId` | `int32_t` | 要查询对称内存地址的卡号，从 0 开始。 |

### 约束说明

`rankId` 必须在通信组内。所选对端的对称内存须支持直接访问。

### 调用示例

```cpp
// 取卡 1 对应窗口的起始地址，供搬运块使用。
auto peerBase = comm.GetPeerMem(1);
```

### `GetRankIdx`

**源码** [`shmem_comm.hpp` L52](../../../../include/catccos/arch/shmem_comm.hpp#L52)

### 功能说明

读取本卡在通信组中的编号，从 0 开始。

### 函数原型

```cpp
CATLASS_DEVICE auto GetRankIdx() const;
```

### 参数说明

无显式参数。

### 约束说明

须在 SHMEM 初始化后、退出通信域前查询。

### 调用示例

```cpp
// 为当前卡选择通信块的起始位置。
auto rank = comm.GetRankIdx();
```

### `GetRankSize`

**源码** [`shmem_comm.hpp` L55](../../../../include/catccos/arch/shmem_comm.hpp#L55)

### 功能说明

读取通信组总卡数。

### 函数原型

```cpp
CATLASS_DEVICE auto GetRankSize() const;
```

### 参数说明

无显式参数。

### 约束说明

SHMEM 须处于已初始化状态。

### 调用示例

```cpp
// 以参与卡数作为对端遍历上界。
auto ranks = comm.GetRankSize();
```

## 样例与源码

- [`allgather_matmul_optional_backend/allgather_matmul_shmem`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README.md) · [`allgather_matmul_device.h`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/allgather_matmul_device.h)
- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/README.md) · [`ascend950_allgather_matmul_shmem_device.h`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/ascend950_allgather_matmul_shmem_device.h)
