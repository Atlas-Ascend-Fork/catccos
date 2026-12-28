# Ascend950HcommComm

[简体中文](../../../zh/api/arch/ascend950_hcomm_comm.md)

> [Source](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

Initialize HCOMM and run FP16 AllGather. This wrapper's `CrossRankSync` does nothing.

**Operators** AllGather + MatMul with a selectable backend · **Model** General

`GetPeerMem` returns local workspace. Check the return value of `AllGather` for completion. `CrossRankSync` has no effect on this backend.

**Inheritance** `Ascend950HcommComm<TilingData_>` has no explicit base class. `TilingData_` defines the host tiling structure. `Params` stores its address and communication settings.

## API Index

| API | Description |
| --- | --- |
| [`Init`](#init) | Store the workspace and rank count. The AIV initializes communication through HCCL. Return `false` if tiling setup fails. |
| [`AllGather`](#allgather) | Gather FP16 inputs in rank order. Return `false` if submission or completion fails. |
| [`Finalize`](#finalize) | Synchronize cores before closing the HCOMM session. |
| [`CrossRankSync`](#crossranksync) | No operation. Provided for a uniform backend interface. |
| [`GetPeerMem`](#getpeermem) | Return the local workspace base regardless of the rank argument. |
| [`GetRankIdx`](#getrankidx) | Always return 0. HCOMM places gathered data in rank order without looking up the local rank. |
| [`GetRankSize`](#getranksize) | Return the number of ranks in the group. |

## Template Parameters

### [`Ascend950HcommComm`](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L27)

```cpp
template <class TilingData_>
class Ascend950HcommComm;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `TilingData_` | `class` | Host-generated tiling and communication configuration type. |

## Runtime Parameters

### [`Params`](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L33)

| Parameter | Type and default | Description |
| --- | --- | --- |
| `tilingData` | `TilingData*` | Address of the host-generated communication and tiling configuration. |
| `ccTilingOffset` | `uint64_t` | Byte offset of the communication configuration within the tiling data. |
| `workspace` | `GM_ADDR` | Base address of the HCOMM workspace. |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |

## API Reference

### `Init`

**Source** [`ascend950_hcomm_comm.hpp` L52](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L52)

### Description

Store the workspace and rank count. The AIV initializes communication through HCCL. Return `false` if tiling setup fails.

### Declaration

```cpp
CATLASS_DEVICE bool Init(Params const& params);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `params` | `Params const&` | Parameters for this implementation. See the table on this page or the corresponding kernel. |

### Constraints

`tilingData` and `ccTilingOffset` must refer to the same host tiling result. Only the AIV initializes HCOMM. Stop this gather if initialization returns `false`.

### Example

```cpp
// Configure communication for this AllGather round.
bool ok = comm.Init(params);
```

### `AllGather`

**Source** [`ascend950_hcomm_comm.hpp` L79](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L79)

### Description

Gather FP16 inputs in rank order. Return `false` if submission or completion fails.

### Declaration

```cpp
CATLASS_DEVICE bool AllGather(
    GM_ADDR sendBuffer, GM_ADDR recvBuffer, uint64_t sendCount, uint64_t strideCount);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `sendBuffer` | `GM_ADDR` | Start of the local FP16 send buffer. |
| `recvBuffer` | `GM_ADDR` | Local receive buffer for shards in source rank order. |
| `sendCount` | `uint64_t` | Number of FP16 elements contributed by the local rank. |
| `strideCount` | `uint64_t` | Distance in elements between consecutive source shards in the receive buffer. |

### Constraints

All ranks submit FP16 inputs in the same order. `sendCount` counts elements. The receive buffer must hold all shards spaced by `strideCount`.

### Example

```cpp
// Wait for this gather to succeed before reading the receive buffer.
bool ready = comm.AllGather(sendBuffer, recvBuffer, sendCount, strideCount);
```

### `Finalize`

**Source** [`ascend950_hcomm_comm.hpp` L118](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L118)

### Description

Synchronize cores before closing the HCOMM session.

### Declaration

```cpp
CATLASS_DEVICE void Finalize();
```

### Parameters

No explicit parameters.

### Constraints

This call synchronizes local cores. All participating cores must reach the same endpoint. Do not submit more gathers after this call.

### Example

```cpp
// Close communication after the last AllGather round.
comm.Finalize();
```

### `CrossRankSync`

**Source** [`ascend950_hcomm_comm.hpp` L131](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L131)

### Description

No operation. Provided for a uniform backend interface.

### Declaration

```cpp
CATLASS_DEVICE void CrossRankSync();
```

### Parameters

No explicit parameters.

### Constraints

This overload performs no synchronization. Check the result of `AllGather` for completion.

### Example

```cpp
// Common backend call. HCOMM does nothing here.
comm.CrossRankSync();
```

### `GetPeerMem`

**Source** [`ascend950_hcomm_comm.hpp` L137](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L137) · [L140](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L140)

### Description

Return the local workspace base regardless of the rank argument.

### Declaration

```cpp
CATLASS_DEVICE auto GetPeerMem() const;
CATLASS_DEVICE auto GetPeerMem(int32_t) const;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| *(unused)* | `int32_t` | Rank argument retained for backend compatibility. Any value returns the local workspace base. |

### Constraints

This wrapper exposes only local workspace. The overload that takes a rank ignores that argument.

### Example

```cpp
// Get the local workspace for the gathered result.
auto base = comm.GetPeerMem();
```

### `GetRankIdx`

**Source** [`ascend950_hcomm_comm.hpp` L143](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L143)

### Description

Always return 0. HCOMM places gathered data in rank order without looking up the local rank.

### Declaration

```cpp
CATLASS_DEVICE uint32_t GetRankIdx() const;
```

### Parameters

No explicit parameters.

### Constraints

The result is always 0. Do not use it to identify the calling process's rank.

### Example

```cpp
// Read the placeholder value. Results still follow rank order.
auto rank = comm.GetRankIdx();
```

### `GetRankSize`

**Source** [`ascend950_hcomm_comm.hpp` L151](../../../../include/catccos/arch/ascend950_hcomm_comm.hpp#L151)

### Description

Return the number of ranks in the group.

### Declaration

```cpp
CATLASS_DEVICE uint32_t GetRankSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Initialize this backend first. The result comes from `Params::rankSize`.

### Example

```cpp
// Use the group size as the upper bound when iterating over peers.
auto ranks = comm.GetRankSize();
```

## Examples and Source Code

- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)
