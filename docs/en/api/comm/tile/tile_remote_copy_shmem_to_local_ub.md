# TileRemoteCopyShmemToLocalUb

[简体中文](../../../../zh/api/comm/tile/tile_remote_copy_shmem_to_local_ub.md)

> [Source](../../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`tile_remote_copy_shmem_to_local_ub.hpp` L22](../../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp#L22) · `Catccos::Comm::Tile`

## Description

A generic tile template that reads peer symmetric memory into local UB.

**Operators** Remote reads · **Model** General

**Inheritance** `TileRemoteCopyShmemToLocalUb` is a class template. `operator()` deduces tensor types from the arguments. No explicit base class.

## Signature

```cpp
template <class ArchTag, class TensorOut_, class TensorIn_>
class TileRemoteCopyShmemToLocalUb {
public:
    template <class TensorOut, class TensorIn>
    void operator()(TensorOut& tensorOut, TensorIn& tensorIn, uint32_t rankId, AscendC::TEventID eventId);
};
```

## Parameters

### Template Parameters

### [`TileRemoteCopyShmemToLocalUb`](../../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp#L12)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `ArchTag` | `class` | Architecture tag selecting available instructions and copy implementations. |
| `TensorOut_` | `class` | Destination tensor type in local UB. |
| `TensorIn_` | `class` | Source tensor type in peer symmetric memory. |

### Copy Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `tensorOut` | `TensorOut&` | Destination tensor in local UB. The layout and current coordinates determine the write origin. |
| `tensorIn` | `TensorIn&` | Source tensor in peer symmetric memory. Its shape gives the rows and elements per row to transfer. |
| `rankId` | `uint32_t` | Source rank providing the data. |
| `eventId` | `AscendC::TEventID` | Event ID for pipeline synchronization within the core. |

## Constraints

Both tensors must provide 2D shapes, coordinates, and strides. The input specifies rows and columns. Row strides count elements. Requests may remain in flight on return. Wait for completion before reusing UB.

## Example

```cpp
// Read peer shared memory asynchronously. Consume UB data after completion.
tileCopy(ubOut, shmemIn, rankId, eventId);
```

Referenced by · [MatMul AllReduce (shallow fusion)](../../dgemm/kernel/matmul_allreduce_shallow_fusion.md) · [MatMul ReduceScatter (shallow fusion)](../../dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md)
