# AllGather MatMul (Selectable Backend)

[简体中文](../../../../zh/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md)

> [Source](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

AllGather MatMul on Ascend 950PR&950DT series products. The SHMEM example writes local A to symmetric memory on each rank with MTE PUT. The HCCL example calls CCU AllGather to collect A from all ranks in the local workspace. Both paths write results in source rank order.

## Class Template Overview

[`Ascend950AllGatherMatmulWithLocalOptionalBackend`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L47) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L219) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockScheduler_, class BlockAllGatherScheduler_,
    uint32_t WORKSPACE_STAGES_, class CommBackend_>
class Ascend950AllGatherMatmulWithLocalOptionalBackend {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockAllGather_` | `class` | Transfer block for the SHMEM path. The HCCL path calls the communication backend's `AllGather` directly. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `BlockAllGatherScheduler_` | `class` | Assigns row blocks and destination ranks for SHMEM. The collective communication interface handles scheduling for HCCL. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CommBackend_` | `class` | `Arch::ShmemComm` supplies peer addresses and synchronization across ranks. `Arch::Ascend950HcommComm` provides FP16 collectives. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The SHMEM example constructs `Params` with `ToUnderlyingArguments`. The HCCL custom operator constructs `Params` directly on the device, passes communication context settings in `backendParams`, and sets `ptrSymmetric` to null. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L170) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L154)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the number of rows contributed by each rank, K is the shared dimension, and N is the local output column count. |
| `rankIdx` | `uint32_t` | Local rank index for SHMEM. The HCCL example sets this field to 0 when constructing `Params` directly. The HCCL context identifies the participating ranks. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Local input A of shape `[M, K]`. Each round contributes a contiguous range of rows along M. |
| `ptrB` | `GM_ADDR` | Local weight matrix B of shape `[K, N]`. AllGather excludes B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`. Row block i holds the product of A from source i and local B. |
| `ptrSymmetric` | `GM_ADDR` | Base address of the SHMEM symmetric region, which stores row blocks of A by buffer slot and source rank. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L80)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `rankIdx`, `rankSize`, `commInterval`, and `ptrSymmetric`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | Local input A of shape `[M, K]`. Each round contributes a contiguous range of rows along M. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `__gm__ ElementB*` | Local weight matrix B of shape `[K, N]`. AllGather excludes B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrC` | `__gm__ ElementC*` | Output C of shape `[RankSize × M, N]`. Row block i holds the product of A from source i and local B. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutGatherSrc` | `LayoutGatherSrc` | Shape and strides of the input shard before gathering for computing block offsets. |
| `backendParams` | `BackendParams` | Constructed from `ptrSymmetric` for SHMEM. The HCCL path takes tiling data, the communication configuration offset, workspace, and total rank count. |
| `allGatherParams` | `BlockAllGatherParams` | Transfer settings for the AllGather communication block. |
| `commParams` | `BlockCommParams` | Communication scheduler settings for assigning shards and choosing destination ranks. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Process all ranks' shards of A in the same round through the selected backend.
using Kernel = Catccos::DGemm::Kernel::Ascend950AllGatherMatmulWithLocalOptionalBackend<
    BlockMmad, BlockAllGather, BlockMmadScheduler, BlockScheduler, 2, CommBackend>;

Kernel op;
op(params);
```

- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp#L78)
- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/README_en.md) · [`ascend950_allgather_matmul_shmem_device.h`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/ascend950_allgather_matmul_shmem_device.h#L79)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- The parameter source must match `CommBackend_`. For SHMEM, pass the symmetric region. For HCCL, obtain the window and rank index from the communication context on the device.
