# ShmemComm

[简体中文](../../../zh/api/arch/shmem_comm.md)

> [Source](../../../../include/catccos/arch/shmem_comm.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

Locate each rank's symmetric memory, query rank IDs and synchronize ranks.

**Operators** AllGather + MatMul with a selectable backend · **Model** General

**Inheritance** `ShmemComm` is a non-template class with no explicit base. It stores the symmetric pointer supplied in `Params`. SHMEM manages the group.

## API Index

| API | Description |
| --- | --- |
| [`ShmemComm`](#shmemcomm) | Construct the SHMEM backend and save the local symmetric memory base. |
| [`Init`](#init) | Update the symmetric memory base stored in this object. |
| [`CrossRankSync`](#crossranksync) | Call `aclshmemx_barrier_all_vec()` to wait for all ranks. |
| [`GetPeerMem`](#getpeermem) | With no argument, return the local symmetric memory base. With a rank ID, use `shmem_ptr` to obtain the corresponding address on that rank. |
| [`GetRankIdx`](#getrankidx) | Return the zero-based local rank within the group. |
| [`GetRankSize`](#getranksize) | Return the number of ranks in the group. |

## Runtime Parameters

### [`Params`](../../../../include/catccos/arch/shmem_comm.hpp#L23)

| Parameter | Type and default | Description |
| --- | --- | --- |
| `ptrSymmetric` | `GM_ADDR` | Local symmetric memory base. |

## API Reference

### `ShmemComm`

**Source** [`shmem_comm.hpp` L37](../../../../include/catccos/arch/shmem_comm.hpp#L37)

### Description

Construct the SHMEM backend and save the local symmetric memory base.

### Declaration

```cpp
CATLASS_DEVICE ShmemComm(Params const& params_);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Parameters for this implementation. See the table on this page or the corresponding kernel. |

### Constraints

`ptrSymmetric` must refer to an allocated symmetric region in the current SHMEM group.

### Example

```cpp
// Pass the local symmetric region to the SHMEM backend for AllGather.
Catccos::Arch::ShmemComm comm(params);
```

### `Init`

**Source** [`shmem_comm.hpp` L40](../../../../include/catccos/arch/shmem_comm.hpp#L40)

### Description

Update the symmetric memory base stored in this object.

### Declaration

```cpp
CATLASS_DEVICE void Init(Params const& params_);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params_` | `Params const&` | Parameters for this implementation. See the table on this page or the corresponding kernel. |

### Constraints

`ptrSymmetric` must refer to an allocated symmetric region in the current SHMEM group.

### Example

```cpp
// Configure communication for this AllGather round.
comm.Init(params);
```

### `CrossRankSync`

**Source** [`shmem_comm.hpp` L43](../../../../include/catccos/arch/shmem_comm.hpp#L43)

### Description

Call `aclshmemx_barrier_all_vec()` to wait for all ranks.

### Declaration

```cpp
CATLASS_DEVICE void CrossRankSync();
```

### Parameters

No explicit parameters.

### Constraints

All ranks must enter SHMEM barriers in the same order.

### Example

```cpp
// Exchange progress before switching communication stages.
comm.CrossRankSync();
```

### `GetPeerMem`

**Source** [`shmem_comm.hpp` L46](../../../../include/catccos/arch/shmem_comm.hpp#L46) · [L49](../../../../include/catccos/arch/shmem_comm.hpp#L49)

### Description

With no argument, return the local symmetric memory base. With a rank ID, use `shmem_ptr` to obtain the corresponding address on that rank.

### Declaration

```cpp
CATLASS_DEVICE auto GetPeerMem() const;
CATLASS_DEVICE auto GetPeerMem(int32_t rankId) const;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `rankId` | `int32_t` | Zero-based ID of the rank whose symmetric memory address you need. |

### Constraints

`rankId` must belong to the communication group. Its symmetric memory must support direct access.

### Example

```cpp
// Get the base of rank 1's window for the copy block.
auto peerBase = comm.GetPeerMem(1);
```

### `GetRankIdx`

**Source** [`shmem_comm.hpp` L52](../../../../include/catccos/arch/shmem_comm.hpp#L52)

### Description

Return the zero-based local rank within the group.

### Declaration

```cpp
CATLASS_DEVICE auto GetRankIdx() const;
```

### Parameters

No explicit parameters.

### Constraints

Query after SHMEM initialization and before leaving the communication group.

### Example

```cpp
// Select the starting communication block for this rank.
auto rank = comm.GetRankIdx();
```

### `GetRankSize`

**Source** [`shmem_comm.hpp` L55](../../../../include/catccos/arch/shmem_comm.hpp#L55)

### Description

Return the number of ranks in the group.

### Declaration

```cpp
CATLASS_DEVICE auto GetRankSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Initialize SHMEM before calling this function.

### Example

```cpp
// Use the group size as the upper bound when iterating over peers.
auto ranks = comm.GetRankSize();
```

## Examples and Source Code

- [`allgather_matmul_optional_backend/allgather_matmul_shmem`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README_en.md) · [`allgather_matmul_device.h`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/allgather_matmul_device.h)
- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/README_en.md) · [`ascend950_allgather_matmul_shmem_device.h`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/ascend950_allgather_matmul_shmem_device.h)
