# HierarchicalBarrier

[简体中文](../../../../zh/api/comm/kernel/ascend950_hierarchical_barrier.md)

> [Source](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This kernel synchronizes all ranks for hierarchical communication on Ascend 950PR&950DT series products. AIV core 0 on each rank exchanges arrival flags at distances of 1, 2, 4, and so on, doubling the distance each round. With four ranks, the first round confirms the arrival of the local rank and its predecessor. The second round confirms the other two ranks.

## Class Template Overview

[`HierarchicalBarrier`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L25) is a non-template class with no explicit base class. Its nested structure `Params` publicly inherits from `Arguments` and adds `ptrWorkspace`. The AIC specialization of the member function template [`operator()`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L65) is empty. The AIV specialization uses only core 0.

```cpp
namespace Catccos::Comm::Kernel {

class HierarchicalBarrier {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(const Params& params);
};

} // namespace Catccos::Comm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L63) for the conversion. The caller provides the workspace and determines its size with `GetWorkspaceSize`.

#### Host · [`Arguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L31)

| Field | Type and Default | Description |
| --- | --- | --- |
| `rankIdx` | `uint32_t` | Index of the local rank in the communication group, from 0 to RankSize − 1. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `groupSize` | `uint32_t` | Defines groups by `rankIdx / groupSize`. Transfers use UDMA within a group and RDMA between groups. The groups must match the devices' actual communication domains. |
| `epoch` | `uint32_t` | Positive integer shared by all ranks. Increment it each time the workspace is reused. The wait ends when the received value reaches or exceeds this number. |

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L38)

Inherits all fields from `Arguments` and adds the aligned workspace address.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrWorkspace` | `__gm__ uint32_t* = nullptr` | Base address of the synchronization flags, obtained by aligning the supplied workspace address to the slot size. |

## Example

Run this code in a single MIX block with a prepared `HierarchicalBarrier::Params` object named `params`.

```cpp
// Exchange arrival flags for this epoch after data communication completes.
using Kernel = Catccos::Comm::Kernel::HierarchicalBarrier;

Kernel op;
op(params);
```

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README_en.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h#L58)
- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README_en.md) · [`ascend950_hierarchical_alltoall_device.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_device.h#L62)
- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README_en.md) · [`main.cpp`](../../../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L105)

## Constraints

- Wait for the local data kernel and all QP operations to finish before launching one MIX block. Synchronizations that share a workspace or QP must not overlap.
- `groupSize` must be positive, and ranks within a group must be able to communicate over UDMA. All ranks must use the same positive `epoch`. Increment it when reusing the workspace.
