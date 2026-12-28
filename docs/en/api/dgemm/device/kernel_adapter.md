# KernelAdapter

[简体中文](../../../../zh/api/dgemm/device/kernel_adapter.md)

> [Source](../../../../../include/catccos/dgemm/device/kernel_adapter.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Pass converted parameters to the device operator and attach the timing buffer when enabled.

**Operators** Fused kernels launched by DeviceDGemm · **Model** General

Normally called by [DeviceDGemm](device_dgemm.md). `Operator` must define `Params` and support `op(params)`.

`KernelAdapter<Operator>` is a global function template. Its two overloads launch `Operator` with or without an FFTS address.

## API Index

| API | Description |
| --- | --- |
| [`KernelAdapter`](#kerneladapter) | Construct the operator and invoke its device entry. The fftsAddr overload also sets the cross-core synchronization base. |

## API Reference

### `KernelAdapter`

**Source** [`kernel_adapter.hpp` L26](../../../../../include/catccos/dgemm/device/kernel_adapter.hpp#L26) · [L36](../../../../../include/catccos/dgemm/device/kernel_adapter.hpp#L36)

### Description

Construct the operator and invoke its device entry. The fftsAddr overload also sets the cross-core synchronization base.

### Declaration

```cpp
template <class Operator>
CATLASS_GLOBAL void KernelAdapter(typename Operator::Params params, GM_ADDR ptrTimer = nullptr);
template <class Operator>
CATLASS_GLOBAL void KernelAdapter(
    typename Operator::Params params, uint64_t fftsAddr, GM_ADDR ptrTimer = nullptr);
```

### Parameters

`Operator` is the device operator type and must define a nested `Params` type.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params` | `typename Operator::Params` | Parameters for this implementation. See the table on this page or the corresponding kernel. |
| `ptrTimer` | `GM_ADDR = nullptr` | Device address of the timing buffer. |
| `fftsAddr` | `uint64_t` | Base address for cross-core synchronization in this kernel. |

### Constraints

`Operator` must be default-constructible and support `op(params)`. Supply a valid `fftsAddr` for FFTS synchronization.

### Example

```cpp
// Launch the selected fused kernel on a stream from the host.
Catccos::DGemm::Device::KernelAdapter<Kernel><<<blockDim, nullptr, stream>>>(params);
```
