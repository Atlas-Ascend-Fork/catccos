# Ascend950MoeReady

[简体中文](../../../zh/api/detail/ascend950_moe_ready.md)

> [Source](../../../../include/catccos/detail/ascend950_moe_ready.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

`Catccos::Detail::Ascend950MoeReady` provides static methods for calculating offsets and sizes of Dispatch and SwiGLU readiness counters. Each expert counter occupies a separate 64-byte cache line.

**Operators** Dispatch FFN Combine · **Model** MoE

**Inheritance** `Ascend950MoeReady` is a non-template struct with no explicit base. All functions are static and support compile-time evaluation.

## API Index

| API | Description |
| --- | --- |
| [`Align`](#align) | Round a byte count up to the specified boundary. |
| [`CounterBytes`](#counterbytes) | Return the size of the local expert counters in bytes, `localExperts × 64`. |
| [`DispatchOffset`](#dispatchoffset) | Return the byte offset of the Dispatch counters from `gmmAllToAllWorkspace`. They follow the destination offset table on a 64-byte boundary. |
| [`SwigluRegionBytes`](#swigluregionbytes) | Take the larger of the staging area and the expert counters, then round up to 512 bytes. |
| [`DispatchRegionBytes`](#dispatchregionbytes) | Take the larger of the staging area and `DispatchOffset + CounterBytes`, then round up to 512 bytes. |

## API Reference

### `Align`

**Source** [`ascend950_moe_ready.hpp` L25](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L25)

### Description

Round a byte count up to the specified boundary.

### Declaration

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t Align(uint64_t bytes, uint64_t alignment = 512);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `bytes` | `uint64_t` | Byte count to align. |
| `alignment` | `uint64_t = 512` | Alignment in bytes. Must be positive. |

### Constraints

Use a nonzero byte alignment.

### Example

```cpp
// Pad the counters to a 64-byte boundary.
auto bytes = Catccos::Detail::Ascend950MoeReady::Align(96, 64);
```

### `CounterBytes`

**Source** [`ascend950_moe_ready.hpp` L31](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L31)

### Description

Return the size of the local expert counters in bytes, `localExperts × 64`.

### Declaration

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t CounterBytes(uint32_t localExperts);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `localExperts` | `uint32_t` | Number of experts on this rank. |

### Constraints

Pass the local expert count. Each counter slot takes 64 bytes.

### Example

```cpp
// Calculate the storage for eight local expert counters.
auto bytes = Catccos::Detail::Ascend950MoeReady::CounterBytes(8);
```

### `DispatchOffset`

**Source** [`ascend950_moe_ready.hpp` L37](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L37)

### Description

Return the byte offset of the Dispatch counters from `gmmAllToAllWorkspace`. They follow the destination offset table on a 64-byte boundary.

### Declaration

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t DispatchOffset(
    uint32_t ranks, uint32_t localExperts);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `ranks` | `uint32_t` | Total number of ranks (`RankSize`). |
| `localExperts` | `uint32_t` | Number of experts on this rank. |

### Constraints

All ranks must use the same rank count and local expert count for this layout.

### Example

```cpp
// Locate the readiness counters after the destination offset table.
auto bytes = Catccos::Detail::Ascend950MoeReady::DispatchOffset(8, 4);
```

### `SwigluRegionBytes`

**Source** [`ascend950_moe_ready.hpp` L43](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L43)

### Description

Take the larger of the staging area and the expert counters, then round up to 512 bytes.

### Declaration

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t SwigluRegionBytes(
    uint64_t stagingBytes, uint32_t localExperts);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `stagingBytes` | `uint64_t` | Size in bytes of the staging area shared with the counters. |
| `localExperts` | `uint32_t` | Number of experts on this rank. |

### Constraints

Specify `stagingBytes` in bytes and use the actual local expert count.

### Example

```cpp
// Reserve enough space for the larger of the SwiGLU staging area and the counters.
auto bytes = Catccos::Detail::Ascend950MoeReady::SwigluRegionBytes(stagingBytes, 4);
```

### `DispatchRegionBytes`

**Source** [`ascend950_moe_ready.hpp` L50](../../../../include/catccos/detail/ascend950_moe_ready.hpp#L50)

### Description

Take the larger of the staging area and `DispatchOffset + CounterBytes`, then round up to 512 bytes.

### Declaration

```cpp
CATLASS_HOST_DEVICE static constexpr uint64_t DispatchRegionBytes(
    uint64_t stagingBytes, uint32_t ranks, uint32_t localExperts);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `stagingBytes` | `uint64_t` | Size in bytes of the staging area shared with the counters. |
| `ranks` | `uint32_t` | Total number of ranks (`RankSize`). |
| `localExperts` | `uint32_t` | Number of experts on this rank. |

### Constraints

Pass the symmetric staging size in bytes and use the same layout parameters on every rank.

### Example

```cpp
// Calculate the space shared by dispatch data and synchronization flags.
auto bytes = Catccos::Detail::Ascend950MoeReady::DispatchRegionBytes(stagingBytes, 8, 4);
```

## Examples and Source Code

- [`ascend950_dispatch_ffn_combine`](../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
