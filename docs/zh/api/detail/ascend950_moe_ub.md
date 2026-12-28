# Ascend950MoeUb

[English](../../../en/api/detail/ascend950_moe_ub.md)

> [代码位置](../../../../include/catccos/detail/ascend950_moe_ub.h) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

`Catccos::Detail::Ascend950MoeUb` 提供静态方法，分别估算量化、分发及还原 Token 顺序所需的 UB。每个阶段的容量上限为 256 KiB。

适用算子　Dispatch FFN Combine　·　模型类型　MoE

**继承关系** `Ascend950MoeUb` 是非模板结构体，无显式基类。静态成员 `kCapacityBytes` 为 256 KiB。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`Align`](#align) | 将字节数向上取整到指定边界。 |
| [`InputQuantBytes`](#inputquantbytes) | 计算输入量化需要的 UB 字节数，包含缩放因子和双缓冲空间。 |
| [`DispatchBytes`](#dispatchbytes) | 计算分发量化数据及缩放因子需要的 UB 字节数。 |
| [`UnpermuteBytes`](#unpermutebytes) | 计算还原 Token 顺序需要的 UB 字节数。若 `aivNum` 为 0，则返回容量上限加 1。 |
| [`Fits`](#fits) | 三个阶段各自所需的 UB 均不超过 256 KiB 时返回 `true`。若 `aivNum` 为 0，返回 `false`。 |

## 接口说明

### `Align`

**源码** [`ascend950_moe_ub.h` L23](../../../../include/catccos/detail/ascend950_moe_ub.h#L23)

### 功能说明

将字节数向上取整到指定边界。

### 函数原型

```cpp
static constexpr uint64_t Align(uint64_t bytes, uint64_t alignment);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `bytes` | `uint64_t` | 待对齐的字节数。 |
| `alignment` | `uint64_t` | 对齐粒度，以字节计，须大于 0。 |

### 约束说明

对齐粒度不能为零，单位为字节。

### 调用示例

```cpp
// 按 64 字节补齐计数区。
auto bytes = Catccos::Detail::Ascend950MoeUb::Align(96, 64);
```

### `InputQuantBytes`

**源码** [`ascend950_moe_ub.h` L28](../../../../include/catccos/detail/ascend950_moe_ub.h#L28)

### 功能说明

计算输入量化需要的 UB 字节数，包含缩放因子和双缓冲空间。

### 函数原型

```cpp
static constexpr uint64_t InputQuantBytes(uint32_t hidden);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |

### 约束说明

按两级缓冲、每级至少一行估算。`hidden` 以元素为单位。

### 调用示例

```cpp
// 估算一行 BF16 输入转 FP8 时的 UB 用量。
auto bytes = Catccos::Detail::Ascend950MoeUb::InputQuantBytes(4096);
```

### `DispatchBytes`

**源码** [`ascend950_moe_ub.h` L36](../../../../include/catccos/detail/ascend950_moe_ub.h#L36)

### 功能说明

计算分发量化数据及缩放因子需要的 UB 字节数。

### 函数原型

```cpp
static constexpr uint64_t DispatchBytes(uint32_t hidden);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |

### 约束说明

按每个缓冲区两行打包数据计算，含 Scale 和行对齐。

### 调用示例

```cpp
// 估算分发阶段的双缓冲 UB 用量。
auto bytes = Catccos::Detail::Ascend950MoeUb::DispatchBytes(4096);
```

### `UnpermuteBytes`

**源码** [`ascend950_moe_ub.h` L44](../../../../include/catccos/detail/ascend950_moe_ub.h#L44)

### 功能说明

计算还原 Token 顺序需要的 UB 字节数。若 `aivNum` 为 0，则返回容量上限加 1。

### 函数原型

```cpp
static constexpr uint64_t UnpermuteBytes(
    uint32_t m, uint32_t hidden, uint32_t topK, uint32_t aivNum);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `m` | `uint32_t` | 本次处理的有效行数。 |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |
| `topK` | `uint32_t` | 每个 Token 选中的专家数。 |
| `aivNum` | `uint32_t` | 参与还原 Token 顺序的 AIV 核数，用于估算每核处理的行数。 |

### 约束说明

`aivNum` 须为正，传 0 时返回容量上限加一。

### 调用示例

```cpp
// 按实际行数、隐藏维、TopK 和可用 AIV 数估算恢复原顺序所需的 UB。
auto bytes = Catccos::Detail::Ascend950MoeUb::UnpermuteBytes(1024, 4096, 8, 32);
```

### `Fits`

**源码** [`ascend950_moe_ub.h` L56](../../../../include/catccos/detail/ascend950_moe_ub.h#L56)

### 功能说明

三个阶段各自所需的 UB 均不超过 256 KiB 时返回 `true`。若 `aivNum` 为 0，返回 `false`。

### 函数原型

```cpp
static constexpr bool Fits(uint32_t m, uint32_t hidden, uint32_t topK, uint32_t aivNum);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `m` | `uint32_t` | 本次处理的有效行数。 |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |
| `topK` | `uint32_t` | 每个 Token 选中的专家数。 |
| `aivNum` | `uint32_t` | 参与还原 Token 顺序的 AIV 核数，用于估算每核处理的行数。 |

### 约束说明

三个阶段复用 UB，每个阶段都不能超过 256 KiB。此检查不覆盖其他独立工作区。

### 调用示例

```cpp
// 检查当前配置能否容纳量化、分发及还原各阶段。
auto fits = Catccos::Detail::Ascend950MoeUb::Fits(1024, 4096, 8, 32);
```

## 样例与源码

- [`ascend950_dispatch_ffn_combine`](../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`main.cpp`](../../../../examples/ascend950_dispatch_ffn_combine/main.cpp)
