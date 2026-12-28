# HcclComm

[简体中文](../../../zh/api/arch/hccl_comm.md)

> [Source](../../../../include/catccos/arch/hccl_comm.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

Access communication windows through MC², query rank IDs and synchronize ranks.

**Operators** AllGather + MatMul with a selectable backend · **Model** General

**Inheritance** `HcclComm<MAX_RANK_NUM_>` has no explicit base class. The template argument bounds the address table. `Params` supplies the communication settings.

## API Index

| API | Description |
| --- | --- |
| [`StoreElement`](#storeelement) | Write a value to a GM address. |
| [`LoadElement`](#loadelement) | Read a GM element to check a synchronization flag. |
| [`Dcci`](#dcci) | Flush the cache line containing the address. |
| [`WaitUntilEqualForBarrier`](#waituntilequalforbarrier) | Poll until the counter equals `cmpVal` or `cmpVal + 1` and return the observed value. The latter means the peer has entered the next round. |
| [`HcclComm`](#hcclcomm) | Initialize the HCCL backend with the supplied parameters. |
| [`Init`](#init) | Bind the communication windows and rank group to this backend. |
| [`CrossRankSync`](#crossranksync) | Exchange synchronization counters at the end of each rank's window and wait for all ranks. |
| [`GetPeerMem`](#getpeermem) | Return the local communication window by default or the specified rank's window. |
| [`GetRankIdx`](#getrankidx) | Return the zero-based local rank within the group. |
| [`GetRankSize`](#getranksize) | Return the number of ranks in the group. |

## Template Parameters

### [`HcclComm`](../../../../include/catccos/arch/hccl_comm.hpp#L67)

```cpp
template <int32_t MAX_RANK_NUM_>
class HcclComm;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `MAX_RANK_NUM_` | `int32_t` | Maximum supported ranks. Determines the address table or slot capacity. |

## Runtime Parameters

### [`Params`](../../../../include/catccos/arch/hccl_comm.hpp#L72)

| Parameter | Type and default | Description |
| --- | --- | --- |
| `mc2InitTiling` | `GM_ADDR` | Address of the MC² initialization arguments passed to `hccl_.Init`. |
| `mc2CcTiling` | `GM_ADDR` | Optional collective configuration address. If non-null, the backend calls `hccl_.SetCcTiling`. |
| `segmentSize` | `uint64_t` | Window size in bytes per rank. Reserve the final 1 MiB for flags when using `CrossRankSync`. |

## API Reference

### `StoreElement`

**Source** [`hccl_comm.hpp` L23](../../../../include/catccos/arch/hccl_comm.hpp#L23)

### Description

Write a value to a GM address.

### Declaration

```cpp
template <typename T>
CATLASS_DEVICE void StoreElement(__gm__ T* addr, T val);
```

### Parameters

`T` is the type of the value and the element at the GM address.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `addr` | `__gm__ T*` | GM element to read, write or check. |
| `val` | `T` | Value to write at the specified GM address. |

### Constraints

Match the width and alignment of `T`. Maintain cache coherence when publishing flags to peers.

### Example

```cpp
// Write the current barrier round.
Catccos::Arch::StoreElement(syncRemote, count);
```

### `LoadElement`

**Source** [`hccl_comm.hpp` L29](../../../../include/catccos/arch/hccl_comm.hpp#L29)

### Description

Read a GM element to check a synchronization flag.

### Declaration

```cpp
template <typename T>
CATLASS_DEVICE T LoadElement(__gm__ T* cache);
```

### Parameters

`T` is both the GM element type and the return type.

| Parameter | Type and default | Description |
| --- | --- | --- |
| `cache` | `__gm__ T*` | Address of the GM element to read. |

### Constraints

Read one `T`. Refresh the cache as needed before polling a flag modified by a peer.

### Example

```cpp
// Read the local barrier round.
auto count = Catccos::Arch::LoadElement(syncBase);
```

### `Dcci`

**Source** [`hccl_comm.hpp` L35](../../../../include/catccos/arch/hccl_comm.hpp#L35)

### Description

Flush the cache line containing the address.

### Declaration

```cpp
CATLASS_DEVICE void Dcci(__gm__ uint8_t* addr);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `addr` | `__gm__ uint8_t*` | GM element to read, write or check. |

### Constraints

Only cleans and invalidates the cache line containing the address. It does not synchronize cores or ranks.

### Example

```cpp
// Flush the progress flag to GM.
Catccos::Arch::Dcci(reinterpret_cast<__gm__ uint8_t*>(syncRemote));
```

### `WaitUntilEqualForBarrier`

**Source** [`hccl_comm.hpp` L48](../../../../include/catccos/arch/hccl_comm.hpp#L48)

### Description

Poll until the counter equals `cmpVal` or `cmpVal + 1` and return the observed value. The latter means the peer has entered the next round.

### Declaration

```cpp
CATLASS_DEVICE int32_t WaitUntilEqualForBarrier(__gm__ int32_t* sigAddr, int32_t cmpVal);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `sigAddr` | `__gm__ int32_t*` | GM address of the synchronization counter. |
| `cmpVal` | `int32_t` | Target counter for this round. |

### Constraints

Only the target and its successor are accepted. Skipping both values can block indefinitely.

### Example

```cpp
// Check that the source has reached this barrier or the next one.
auto seen = Catccos::Arch::WaitUntilEqualForBarrier(syncCheck, count);
```

### `HcclComm`

**Source** [`hccl_comm.hpp` L90](../../../../include/catccos/arch/hccl_comm.hpp#L90)

### Description

Initialize the HCCL backend with the supplied parameters.

### Declaration

```cpp
CATLASS_DEVICE HcclComm(Params const& params);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params` | `Params const&` | Parameters for this implementation. See the table on this page or the corresponding kernel. |

### Constraints

Prepare the MC² context and initialization tiling on the host. The actual rank count must not exceed `MAX_RANK_NUM_`.

### Example

```cpp
// Create a backend for up to eight ranks with prepared MC² arguments.
Catccos::Arch::HcclComm<8> comm(params);
```

### `Init`

**Source** [`hccl_comm.hpp` L93](../../../../include/catccos/arch/hccl_comm.hpp#L93)

### Description

Bind the communication windows and rank group to this backend.

### Declaration

```cpp
CATLASS_DEVICE void Init(Params const& params);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params` | `Params const&` | Parameters for this implementation. See the table on this page or the corresponding kernel. |

### Constraints

Prepare the MC² context and initialization tiling on the host. The actual rank count must not exceed `MAX_RANK_NUM_`.

### Example

```cpp
// Configure communication for this AllGather round.
comm.Init(params);
```

### `CrossRankSync`

**Source** [`hccl_comm.hpp` L111](../../../../include/catccos/arch/hccl_comm.hpp#L111)

### Description

Exchange synchronization counters at the end of each rank's window and wait for all ranks.

### Declaration

```cpp
CATLASS_DEVICE void CrossRankSync();
```

### Parameters

No explicit parameters.

### Constraints

Reserve 1 MiB at the end of each communication window for flags. Enter in the same order on all ranks and keep data out of the flag region.

### Example

```cpp
// Exchange progress before switching communication stages.
comm.CrossRankSync();
```

### `GetPeerMem`

**Source** [`hccl_comm.hpp` L134](../../../../include/catccos/arch/hccl_comm.hpp#L134) · [L137](../../../../include/catccos/arch/hccl_comm.hpp#L137)

### Description

Return the local communication window by default or the specified rank's window.

### Declaration

```cpp
CATLASS_DEVICE auto GetPeerMem() const;
CATLASS_DEVICE auto GetPeerMem(int32_t rankId) const;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `rankId` | `int32_t` | Zero-based rank whose window to retrieve. |

### Constraints

Initialize the backend first and ensure `0 ≤ rankId < GetRankSize()`.

### Example

```cpp
// Get the base of rank 1's window for the copy block.
auto peerBase = comm.GetPeerMem(1);
```

### `GetRankIdx`

**Source** [`hccl_comm.hpp` L140](../../../../include/catccos/arch/hccl_comm.hpp#L140)

### Description

Return the zero-based local rank within the group.

### Declaration

```cpp
CATLASS_DEVICE auto GetRankIdx() const;
```

### Parameters

No explicit parameters.

### Constraints

Call `Init` first to read the HCCL context.

### Example

```cpp
// Select the starting communication block for this rank.
auto rank = comm.GetRankIdx();
```

### `GetRankSize`

**Source** [`hccl_comm.hpp` L143](../../../../include/catccos/arch/hccl_comm.hpp#L143)

### Description

Return the number of ranks in the group.

### Declaration

```cpp
CATLASS_DEVICE auto GetRankSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Call `Init` first. The result is the actual rank count for this domain.

### Example

```cpp
// Use the group size as the upper bound when iterating over peers.
auto ranks = comm.GetRankSize();
```

## Examples and Source Code

- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)
