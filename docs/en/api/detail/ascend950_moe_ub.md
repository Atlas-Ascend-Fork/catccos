# Ascend950MoeUb

[简体中文](../../../zh/api/detail/ascend950_moe_ub.md)

> [Source](../../../../include/catccos/detail/ascend950_moe_ub.h) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

`Catccos::Detail::Ascend950MoeUb` provides static methods to estimate UB requirements for quantization, dispatch and restoring token order. Each stage has a 256 KiB limit.

**Operators** Dispatch FFN Combine · **Model** MoE

**Inheritance** `Ascend950MoeUb` is a non-template struct with no explicit base. Its static member `kCapacityBytes` is 256 KiB.

## API Index

| API | Description |
| --- | --- |
| [`Align`](#align) | Round a byte count up to the specified boundary. |
| [`InputQuantBytes`](#inputquantbytes) | Calculate UB bytes for input quantization, including scales and double buffering. |
| [`DispatchBytes`](#dispatchbytes) | Calculate UB bytes for dispatching quantized data and scales. |
| [`UnpermuteBytes`](#unpermutebytes) | Calculate UB bytes for restoring token order. If `aivNum` is 0, return the capacity limit plus one. |
| [`Fits`](#fits) | Return `true` if each of the three stages fits in 256 KiB of UB. Return `false` if `aivNum` is 0. |

## API Reference

### `Align`

**Source** [`ascend950_moe_ub.h` L23](../../../../include/catccos/detail/ascend950_moe_ub.h#L23)

### Description

Round a byte count up to the specified boundary.

### Declaration

```cpp
static constexpr uint64_t Align(uint64_t bytes, uint64_t alignment);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `bytes` | `uint64_t` | Byte count to align. |
| `alignment` | `uint64_t` | Alignment in bytes. Must be positive. |

### Constraints

Use a nonzero byte alignment.

### Example

```cpp
// Pad the counters to a 64-byte boundary.
auto bytes = Catccos::Detail::Ascend950MoeUb::Align(96, 64);
```

### `InputQuantBytes`

**Source** [`ascend950_moe_ub.h` L28](../../../../include/catccos/detail/ascend950_moe_ub.h#L28)

### Description

Calculate UB bytes for input quantization, including scales and double buffering.

### Declaration

```cpp
static constexpr uint64_t InputQuantBytes(uint32_t hidden);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `hidden` | `uint32_t` | Valid features per token. |

### Constraints

Estimate two stages with at least one row per stage. Specify `hidden` in elements.

### Example

```cpp
// Estimate UB usage for converting a BF16 input row to FP8.
auto bytes = Catccos::Detail::Ascend950MoeUb::InputQuantBytes(4096);
```

### `DispatchBytes`

**Source** [`ascend950_moe_ub.h` L36](../../../../include/catccos/detail/ascend950_moe_ub.h#L36)

### Description

Calculate UB bytes for dispatching quantized data and scales.

### Declaration

```cpp
static constexpr uint64_t DispatchBytes(uint32_t hidden);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `hidden` | `uint32_t` | Valid features per token. |

### Constraints

Allow two packed rows per buffer, including scales and row alignment.

### Example

```cpp
// Estimate double-buffered UB usage for dispatch.
auto bytes = Catccos::Detail::Ascend950MoeUb::DispatchBytes(4096);
```

### `UnpermuteBytes`

**Source** [`ascend950_moe_ub.h` L44](../../../../include/catccos/detail/ascend950_moe_ub.h#L44)

### Description

Calculate UB bytes for restoring token order. If `aivNum` is 0, return the capacity limit plus one.

### Declaration

```cpp
static constexpr uint64_t UnpermuteBytes(
    uint32_t m, uint32_t hidden, uint32_t topK, uint32_t aivNum);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `m` | `uint32_t` | Number of valid rows to process. |
| `hidden` | `uint32_t` | Valid features per token. |
| `topK` | `uint32_t` | Experts selected per token. |
| `aivNum` | `uint32_t` | Number of AIV cores restoring token order. Used to estimate rows per core. |

### Constraints

Use a positive `aivNum`. Zero returns the capacity limit plus one.

### Example

```cpp
// Estimate UB usage from the row count, hidden size, TopK and available AIV cores.
auto bytes = Catccos::Detail::Ascend950MoeUb::UnpermuteBytes(1024, 4096, 8, 32);
```

### `Fits`

**Source** [`ascend950_moe_ub.h` L56](../../../../include/catccos/detail/ascend950_moe_ub.h#L56)

### Description

Return `true` if each of the three stages fits in 256 KiB of UB. Return `false` if `aivNum` is 0.

### Declaration

```cpp
static constexpr bool Fits(uint32_t m, uint32_t hidden, uint32_t topK, uint32_t aivNum);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `m` | `uint32_t` | Number of valid rows to process. |
| `hidden` | `uint32_t` | Valid features per token. |
| `topK` | `uint32_t` | Experts selected per token. |
| `aivNum` | `uint32_t` | Number of AIV cores restoring token order. Used to estimate rows per core. |

### Constraints

The three stages reuse UB. Each must fit in 256 KiB. This check excludes separate workspaces.

### Example

```cpp
// Check whether quantization, dispatch and reordering each fit in UB.
auto fits = Catccos::Detail::Ascend950MoeUb::Fits(1024, 4096, 8, 32);
```

## Examples and Source Code

- [`ascend950_dispatch_ffn_combine`](../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`main.cpp`](../../../../examples/ascend950_dispatch_ffn_combine/main.cpp)
