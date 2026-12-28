# CopyDirect / CopyTransport

[English](../../../en/api/detail/remote_copy_type.md)

> [代码位置](../../../../include/catccos/detail/remote_copy_type.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

组合读写方向和通信方式，选择可用的搬运实现。

适用算子　所有跨卡拷贝　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CopyDirect`](#copydirect) | 指定从哪一侧读、向哪一侧写。 |
| [`CopyTransport`](#copytransport) | 指定搬运数据使用的通信方式。 |

## `CopyDirect`

**源码** [`remote_copy_type.hpp` L17](../../../../include/catccos/detail/remote_copy_type.hpp#L17) · `Catccos::detail`

### 功能说明

指定从哪一侧读、向哪一侧写。

### 函数原型

```cpp
enum class CopyDirect { Put, Get };
```

### 参数说明

**枚举值**

| 名称 | 方向 | 含义 |
| --- | --- | --- |
| `Put` | 本卡 GM → 对端 GM | 本卡把源数据写入对端。 |
| `Get` | 对端 GM → 本卡 GM | 本卡从对端读取源数据。 |

### 输出 确定 TileRemoteCopy 的读写方向。枚举本身不触发传输

### 约束说明

写入对端时用 `Put`，读取对端时用 `Get`。所选 Tile 特化须支持该方向。

### 调用示例

**MatMul ReduceScatter** · AIV 从其他卡拉取需要归约的分片

其他卡把属于本卡的矩阵乘结果放在对称区。本卡通过 Get 读出这些结果，并在算子配置的原子累加模式下写入本卡输出。

```cpp
// 远端提供中间结果，本卡输出是目的地，所以选 Get。
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
// Get 只指定读写方向。累加由外层 AIV 的 SetAtomicAdd 开启。
```

**源码位置** [选择 Get L68](../../../../examples/matmul_reduce_scatter/matmul_reduce_scatter_device.h#L68) · [归约循环 L302](../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L302)

**相关接口** [`CopyTransport`](#copytransport)、[`TileRemoteCopy`](../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29)

## `CopyTransport`

**源码** [`remote_copy_type.hpp` L18](../../../../include/catccos/detail/remote_copy_type.hpp#L18) · `Catccos::detail`

### 功能说明

指定搬运数据使用的通信方式。

### 函数原型

```cpp
enum class CopyTransport { Mte, Rdma, Udma };
```

### 参数说明

**枚举值**

| 名称 | 通信方式 | 含义 |
| --- | --- | --- |
| `Mte` | `MTE` | 经 UB 搬运二维数据，远端地址通过 aclshmem_ptr 获取。 |
| `Rdma` | `RDMA` | 通过 RoCE 在 QP 0 上提交传输并在 Tile 内等待完成。 |
| `Udma` | `UDMA` | 提交非阻塞请求，由调用方在使用结果、发布完成或复用 GM 前等待。 |

### 输出 确定 TileRemoteCopy 的通信实现。枚举本身不触发传输

### 约束说明

传输方式必须与初始化的通信后端、目标设备和 Tile 特化一致。

### 调用示例

**AllGather MatMul（UDMA 版）** · 分别为本地搬运和远端发送选择链路

两条路径的方向都是 Put。编译期选择不同的 CopyTransport，分别生成 MTE 和 UDMA 搬运对象。

```cpp
// 本地路径用 MTE 搬运。
using TileLocalCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    CopyDirect::Put, CopyTransport::Mte>;

// 远端路径仍由本卡发起写入，但交给 UDMA 提交。
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    CopyDirect::Put, CopyTransport::Udma>;
```

**源码位置** [两组 Tile 配置 L65](../../../../examples/ascend950_allgather_matmul_udma/ascend950_allgather_matmul_udma_device.h#L65) · [两条执行路径 L276](../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L276)

**相关接口** [`CopyDirect`](#copydirect)、[`TileRemoteCopy`](../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29)

## 样例与源码

- [`allgather_matmul`](../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../../operators.md)。
