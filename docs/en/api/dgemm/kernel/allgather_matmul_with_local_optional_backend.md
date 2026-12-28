# AllGather MatMul (Selectable Backend)

[简体中文](../../../../zh/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md)

> [Source](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This AllGather MatMul kernel targets dense models on Atlas A2 / Atlas A3. It gathers A through the selected communication backend, computes the local row block first, and writes the products from the other sources to C.

## Class Template Overview

[`AllGatherMatmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L30) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L191) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class PrologueB_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    class CommBackend_, uint32_t WORKSPACE_STAGES_>
class AllGatherMatmul {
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
| `PrologueB_` | `class` | Pads weight matrix B before multiplication. Pass `void` to read the original B directly. |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockComm_` | `class` | Transfers one communication block and specifies the source and destination element types and the transfer method. |
| `BlockMmadScheduler_` | `class` | Assigns matrix multiplication blocks to compute cores and determines each block's coordinates and bounds. |
| `BlockCommScheduler_` | `class` | Assigns communication blocks to cores and determines the peer rank and block coordinates for each task. |
| `CommBackend_` | `class` | Selects the communication backend for AllGather and provides its initialization parameters and communication methods. |
| `WORKSPACE_STAGES_` | `uint32_t` | Number of rotating workspace slots. Rounds separated by this many iterations reuse the same slot. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The SHMEM example constructs `Params` with `ToUnderlyingArguments`. The HCCL example constructs `Params` directly on the device and obtains communication group information and window addresses through `Arch::HcclComm`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L131) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L116)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. M is the local row count, K is the shared dimension, and N is the output column count. AllGather produces `RankSize × M` rows. |
| `rankIdx` | `uint32_t` | Local rank index recorded by the host. The device queries the actual index with `CommBackend::GetRankIdx`. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `commInterval` | `uint32_t` | Number of L1 blocks processed along M per round. Multiply by the rows per L1 block to obtain the rows per round. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrC` | `GM_ADDR` | Output C of shape `[RankSize × M, N]`, ordered by source rank. |
| `ptrWB` | `GM_ADDR` | Workspace address for padding weight matrix B before computation. |
| `ptrSymmetric` | `GM_ADDR` | Base address of the SHMEM symmetric region used to construct `backendParams`. The HCCL example obtains peer addresses from the communication window. |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Core counts along the data block and rank dimensions. |
| `commBlockShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of a communication block, which determine task granularity. |
| `commTileShape` | `MatrixCoord` | `[row, column]`, with `uint32_t` for each dimension. Row and column counts of one tile transfer within a communication block. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L70)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `commInterval`, `ptrA`, `ptrB`, `ptrC`, and `ptrWB`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `layoutWB` | `LayoutWB` | Shape and strides of the B workspace for computing block offsets. |
| `blockCommParams` | `BlockCommParams` | Communication block settings that control the transfer method and granularity within each block. |
| `commSchedulerParams` | `CommSchedulerParams` | Scheduler settings for assigning tasks by data block and rank. |
| `backendParams` | `BackendParams` | The SHMEM path takes the symmetric memory base address. The HCCL path takes `mc2InitTiling`, `mc2CcTiling`, and `segmentSize`. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Gather A through the selected backend and compute the product for each source.
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmul<
    void, BlockMmad, BlockAllGather, BlockMmadScheduler, BlockScheduler, CommBackend, 2>;

Kernel op;
op(params);
```

- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp#L78)
- [`allgather_matmul_optional_backend/allgather_matmul_shmem`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/allgather_matmul_device.h#L84)

## Constraints

- Each rank supplies A of shape `[M, K]` and local B of shape `[K, N]`. Allocate the output for `[RankSize × M, N]` elements.
- The parameter source must match `CommBackend_`. For SHMEM, pass the symmetric region. For HCCL, obtain the window and rank index from the communication context on the device.
