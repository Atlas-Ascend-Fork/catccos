# TileRemoteCopyLocalUbToShmem

[简体中文](../../../../zh/api/comm/tile/tile_remote_copy_local_ub_to_shmem.md)

> [Source](../../../../../include/catccos/comm/tile/tile_remote_copy_local_ub_to_shmem.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`tile_remote_copy_local_ub_to_shmem.hpp` L22](../../../../../include/catccos/comm/tile/tile_remote_copy_local_ub_to_shmem.hpp#L22) · `Catccos::Comm::Tile`

## Description

A generic tile template that writes local UB data to peer symmetric memory.

**Operators** Remote writes · **Model** General

**Inheritance** `TileRemoteCopyLocalUbToShmem` is a class template. `operator()` deduces tensor types from the arguments. No explicit base class.

## Signature

```cpp
template <class ArchTag, class TensorOut_, class TensorIn_>
class TileRemoteCopyLocalUbToShmem {
public:
    template <class TensorOut, class TensorIn>
    void operator()(TensorOut& tensorOut, TensorIn& tensorIn, uint32_t rankId, AscendC::TEventID eventId);
};
```

## Parameters

### Template Parameters

### [`TileRemoteCopyLocalUbToShmem`](../../../../../include/catccos/comm/tile/tile_remote_copy_local_ub_to_shmem.hpp#L12)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `TensorOut_` | `class` | Destination tensor type in peer symmetric memory. |
| `TensorIn_` | `class` | Source tensor type in local UB. |

### Copy Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `tensorOut` | `TensorOut&` | Destination tensor in peer symmetric memory. The layout and current coordinates determine the write origin. |
| `tensorIn` | `TensorIn&` | Source tensor in local UB. Its shape gives the rows and elements per row to transfer. |
| `rankId` | `uint32_t` | Destination rank receiving the data. |
| `eventId` | `AscendC::TEventID` | Event ID for pipeline synchronization within the core. |

## Constraints

Both tensors must provide 2D shapes, coordinates, and strides. The input specifies rows and columns. Row strides count elements. Requests may remain in flight on return. Wait for completion before reusing UB.

## Example

```cpp
// Write a local UB slice asynchronously to peer shared memory.
tileCopy(shmemOut, ubIn, rankId, eventId);
```

Referenced by · [AllGather MatMul (shallow fusion)](../../dgemm/kernel/allgather_matmul_shallow_fusion.md) · [MatMul AllReduce (shallow fusion)](../../dgemm/kernel/matmul_allreduce_shallow_fusion.md)
