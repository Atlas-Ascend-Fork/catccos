# KernelAdapter

[English](../../../../en/api/dgemm/device/kernel_adapter.md)

> [代码位置](../../../../../include/catccos/dgemm/device/kernel_adapter.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

将已转换的参数传给设备算子，并按配置挂接计时区。

适用算子　DeviceDGemm 启动的融合内核　·　模型类型　通用

一般由 [DeviceDGemm](device_dgemm.md) 调用。`Operator` 必须定义 `Params` 并能以 `op(params)` 执行。

`KernelAdapter<Operator>` 是全局函数模板。两个重载分别用于不传和传入 FFTS 地址的场景。`Operator` 是待启动的 Kernel 类型。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`KernelAdapter`](#kerneladapter) | 构造算子并调用设备入口。带 fftsAddr 的重载同时设置跨核同步基址。 |

## 接口说明

### `KernelAdapter`

**源码** [`kernel_adapter.hpp` L26](../../../../../include/catccos/dgemm/device/kernel_adapter.hpp#L26) · [L36](../../../../../include/catccos/dgemm/device/kernel_adapter.hpp#L36)

### 功能说明

构造算子并调用设备入口。带 fftsAddr 的重载同时设置跨核同步基址。

### 函数原型

```cpp
template <class Operator>
CATLASS_GLOBAL void KernelAdapter(typename Operator::Params params, GM_ADDR ptrTimer = nullptr);
template <class Operator>
CATLASS_GLOBAL void KernelAdapter(
    typename Operator::Params params, uint64_t fftsAddr, GM_ADDR ptrTimer = nullptr);
```

### 参数说明

`Operator` 为要启动的设备算子类型，须定义嵌套类型 `Params`。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params` | `typename Operator::Params` | 调用方传入该后端的 `Params` 对象，包含本地地址、对称区基址、rank 信息和本次通信形状。 |
| `ptrTimer` | `GM_ADDR = nullptr` | 设备端性能计时区地址。 |
| `fftsAddr` | `uint64_t` | 执行该 Kernel 所需的跨核同步基址。 |

### 约束说明

`Operator` 必须可默认构造，并支持 `op(params)`。使用 FFTS 同步的 Kernel 要传入有效的 `fftsAddr`。

### 调用示例

```cpp
// Host 在指定流上启动已选定的融合 Kernel。
Catccos::DGemm::Device::KernelAdapter<Kernel><<<blockDim, nullptr, stream>>>(params);
```
