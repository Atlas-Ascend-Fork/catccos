# HierarchicalAllToAll

[简体中文](../../../../zh/api/comm/kernel/ascend950_hierarchical_alltoall.md)

> [Source](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

The hierarchical AllToAll kernel for Ascend 950PR&950DT series products splits the input by destination rank and exchanges the payload and its MX scales separately. Each rank receives data in source rank order. Transfers use MTE locally, UDMA for other ranks in the same group, and RDMA between groups.

## Class Template Overview

[`HierarchicalAllToAll`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L32) is a class template with no explicit base class. The AIV specialization of [`operator()`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L116) transfers data and aggregates ready flags. In the AIC specialization, only core 0 waits for the aggregate result.

```cpp
namespace Catccos::Comm::Kernel {

template <class BlockComm_, class BlockCommScale_, class BlockCommScheduler_>
class HierarchicalAllToAll {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::Comm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockComm_` | `class` | Transfers the payload for each peer using MTE locally, UDMA within a host, or RDMA across hosts. |
| `BlockCommScale_` | `class` | Transfers scale factors in a separate communication block. The payload and scales have distinct layouts. |
| `BlockCommScheduler_` | `class` | Selects the peer rank and transfer method for each core and computes the current block coordinates. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L108) for the conversion. The caller provides the workspace and determines its size with `GetWorkspaceSize`.

#### Host · [`Arguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L49)

| Field | Type and Default | Description |
| --- | --- | --- |
| `m` | `uint32_t` | Number of rows in the data matrix sent to each peer by the local rank. |
| `n` | `uint32_t` | Number of columns in the data matrix sent to each peer by the local rank. Must be a multiple of 32 for MX scale transfers. |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrInput` | `GM_ADDR` | Base address of send data ordered by destination rank, with m × n elements per rank. |
| `ptrOutput` | `GM_ADDR` | Base address of received data ordered by source rank, with m × n elements per source. |
| `qpNum` | `uint32_t = 1` | Number of queue pairs (QPs) per network peer. Set to 1, 2, or 4 to match the SHMEM initialization settings. |
| `ptrInputScale` | `GM_ADDR` | Address of input scales ordered by peer, with n / 32 values per row. |
| `ptrOutputScale` | `GM_ADDR` | Receive address for scales ordered by source rank, with one scale shard per payload shard. |
| `epoch` | `uint32_t = 1` | Positive integer shared by all ranks for this invocation. Increment it when reusing the workspace to avoid accepting stale completion flags. |

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L62)

Fields with matching names and types have the same meaning as in the table above. These include `m`, `n`, `rankIdx`, `rankSize`, and `qpNum`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrInput` | `__gm__ Element*` | Base address of send data ordered by destination rank, with m × n elements per rank. |
| `ptrOutput` | `__gm__ Element*` | Base address of received data ordered by source rank, with m × n elements per source. |
| `peerStrideBytes` | `uint64_t` | Payload size in bytes per peer, rounded up to a multiple of 32 bytes. |
| `scaleN` | `uint32_t` | Number of scales per row, equal to n / 32. |
| `ptrInputScale` | `__gm__ ElementScale*` | Address of input scales ordered by peer, with n / 32 values per row. |
| `ptrOutputScale` | `__gm__ ElementScale*` | Receive address for scales ordered by source rank, with one scale shard per payload shard. |
| `scalePeerStrideBytes` | `uint64_t` | Size in bytes of the scales per peer, rounded up to a multiple of 32 bytes. |
| `ptrWorkspace` | `GM_ADDR` | Symmetric workspace preallocated on each rank. Zero it before first use. It records completion flags by source and aggregates the local receive status. |
| `epoch` | `uint32_t` | Positive integer shared by all ranks for this invocation. Increment it when reusing the workspace to avoid accepting stale completion flags. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// AIV cores send data and scales separately. AIC core 0 waits for local reception to finish.
using Kernel = Catccos::Comm::Kernel::HierarchicalAllToAll<
    BlockComm, BlockCommScale, BlockCommScheduler>;

Kernel op;
op(params);
```

- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README_en.md) · [`ascend950_hierarchical_alltoall_device.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_device.h#L60)

**Direct dependencies** · [Hierarchical Completion Notifications](../tile/tile_hierarchical_ready.md)

## Constraints

- Both `m` and `n` must be positive, and `n` must be a multiple of 32. Partition the payload and scale buffers by peer using their respective 32-byte-aligned strides.
- Assign one AIV core per peer and launch at least RankSize AIV cores. `qpNum` must match the SHMEM initialization settings.
- Zero the symmetric workspace on each rank before first use. All ranks must use the same `epoch` for one invocation. Increment it when reusing the workspace.
