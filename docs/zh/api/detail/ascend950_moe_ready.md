# Ascend950MoeReady

[English](../../../en/api/detail/ascend950_moe_ready.md)

> [代码位置](../../../../include/catccos/detail/ascend950_moe_ready.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

`Catccos::Detail::Ascend950MoeReady` 提供静态方法，计算 Dispatch 与 SwiGLU 就绪计数区的偏移和容量。每个专家的计数独占一条 64 字节缓存行。

适用算子　Dispatch FFN Combine　·　模型类型　MoE

**继承关系** `Ascend950MoeReady` 是非模板结构体，无显式基类。所有接口均为静态函数，可在编译时计算。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`Align`](#align) | 将字节数向上取整到指定边界。 |
| [`CounterBytes`](#counterbytes) | 返回本地专家计数区大小，即 `localExperts × 64` 字节。 |
| [`DispatchOffset`](#dispatchoffset) | 返回 Dispatch 就绪计数区相对 `gmmAllToAllWorkspace` 的字节偏移。该区紧跟目标偏移表，起点按 64 字节对齐。 |
| [`SwigluRegionBytes`](#swigluregionbytes) | 取中转区与专家计数区容量的较大值，向上对齐到 512 字节。 |
| [`DispatchRegionBytes`](#dispatchregionbytes) | 取中转区容量与 `DispatchOffset + CounterBytes` 的较大值，向上对齐到 512 字节。 |

## 接口说明

### `Align`

**源码** [`ascend950_moe_ready.hpp` L25](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L25)

### 功能说明

将字节数向上取整到指定边界。

### 函数原型

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t Align(uint64_t bytes, uint64_t alignment = 512);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `bytes` | `uint64_t` | 待对齐的字节数。 |
| `alignment` | `uint64_t = 512` | 对齐粒度，以字节计，须大于 0。 |

### 约束说明

对齐粒度不能为零，单位为字节。

### 调用示例

```cpp
// 按 64 字节补齐计数区。
auto bytes = Catccos::Detail::Ascend950MoeReady::Align(96, 64);
```

### `CounterBytes`

**源码** [`ascend950_moe_ready.hpp` L31](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L31)

### 功能说明

返回本地专家计数区大小，即 `localExperts × 64` 字节。

### 函数原型

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t CounterBytes(uint32_t localExperts);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `localExperts` | `uint32_t` | 每卡负责的本地专家数。 |

### 约束说明

传入本卡的专家数，每个计数槽占 64 字节。

### 调用示例

```cpp
// 计算本卡 8 个专家的计数区大小。
auto bytes = Catccos::Detail::Ascend950MoeReady::CounterBytes(8);
```

### `DispatchOffset`

**源码** [`ascend950_moe_ready.hpp` L37](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L37)

### 功能说明

返回 Dispatch 就绪计数区相对 `gmmAllToAllWorkspace` 的字节偏移。该区紧跟目标偏移表，起点按 64 字节对齐。

### 函数原型

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t DispatchOffset(
    uint32_t ranks, uint32_t localExperts);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ranks` | `uint32_t` | 总卡数，即 RankSize。 |
| `localExperts` | `uint32_t` | 每卡负责的本地专家数。 |

### 约束说明

各卡须使用一致的卡数和本地专家数计算布局。

### 调用示例

```cpp
// 定位目标偏移表之后的就绪计数区。
auto bytes = Catccos::Detail::Ascend950MoeReady::DispatchOffset(8, 4);
```

### `SwigluRegionBytes`

**源码** [`ascend950_moe_ready.hpp` L43](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L43)

### 功能说明

取中转区与专家计数区容量的较大值，向上对齐到 512 字节。

### 函数原型

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t SwigluRegionBytes(
    uint64_t stagingBytes, uint32_t localExperts);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `stagingBytes` | `uint64_t` | 与就绪计数区复用的中转区容量，以字节计。 |
| `localExperts` | `uint32_t` | 每卡负责的本地专家数。 |

### 约束说明

`stagingBytes` 以字节为单位，专家数是本卡实际数量。

### 调用示例

```cpp
// 按 SwiGLU 暂存区与计数区中的较大值预留空间。
auto bytes = Catccos::Detail::Ascend950MoeReady::SwigluRegionBytes(stagingBytes, 4);
```

### `DispatchRegionBytes`

**源码** [`ascend950_moe_ready.hpp` L50](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L50)

### 功能说明

取中转区容量与 `DispatchOffset + CounterBytes` 的较大值，向上对齐到 512 字节。

### 函数原型

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t DispatchRegionBytes(
    uint64_t stagingBytes, uint32_t ranks, uint32_t localExperts);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `stagingBytes` | `uint64_t` | 与就绪计数区复用的中转区容量，以字节计。 |
| `ranks` | `uint32_t` | 总卡数，即 RankSize。 |
| `localExperts` | `uint32_t` | 每卡负责的本地专家数。 |

### 约束说明

传入对称暂存区字节数，保持各卡的布局参数一致。

### 调用示例

```cpp
// 计算分发数据和同步标记复用的空间。
auto bytes = Catccos::Detail::Ascend950MoeReady::DispatchRegionBytes(stagingBytes, 8, 4);
```

## 样例与源码

- [`ascend950_dispatch_ffn_combine`](../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
