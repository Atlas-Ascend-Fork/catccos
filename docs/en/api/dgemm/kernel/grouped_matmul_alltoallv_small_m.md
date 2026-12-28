# Grouped MatMul AllToAllV (Small M)

[简体中文](../../../../zh/api/dgemm/kernel/grouped_matmul_alltoallv_small_m.md)

> [Source](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Description

This Grouped MatMul AllToAllV kernel targets MoE models on Atlas A2 / Atlas A3. It is designed for workloads in which each expert receives few rows. The kernel computes the expert products, then transfers each rank's result shards according to the global token count table.

## Class Template Overview

[`GroupedMatmulAlltoAllvSmallM`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L20) is a class template with no explicit base class. [`operator()`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L132) has separate specializations for `AscendC::AIC` (matrix computation) and `AscendC::AIV` (communication and vector processing).

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class TensorC_>
class GroupedMatmulAlltoAllvSmallM {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::DGemm::Kernel
```

### Template Parameters

| Name | Type and Default | Role |
| --- | --- | --- |
| `BlockMmad_` | `class` | Computes one matrix multiplication block and defines the input and output types, layouts, and block shape. |
| `BlockEpilogue_` | `class` | Performs AllToAllV by transferring matrix multiplication results according to each expert's token distribution. |
| `BlockScheduler_` | `class` | Assigns matrix multiplication tasks based on the problem shape and supplies block coordinates for each core. |
| `TensorC_` | `class` | Defines the element type and layout of matrix multiplication output C. |
| `CORE_TYPE` | `int32_t = g_coreType` | Template parameter of `operator()`. Selects the compute or communication path based on the core type. |

### Kernel Parameters

The host supplies `Arguments` and the device entry point reads `params`. See [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L119) for the conversion.

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L99)

| Field | Type and Default | Description |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`, with `uint32_t` for each dimension. The three dimensions specify the matrix multiplication problem size M, N, and K. |
| `localExpertNum` | `uint32_t` | Number of local experts assigned to this rank. |
| `globalTokensPerExpert` | `uint8_t*` | INT32 count table of shape `[RankSize, RankSize × localExpertNum]`. Each column represents a global expert. Summing along the first dimension gives that expert's compute row count. |
| `ptrA` | `uint8_t*` | Base address of the left operand A. |
| `layoutA` | `LayoutA` | Shape and strides of the left operand A for computing block offsets. |
| `ptrB` | `uint8_t*` | Base address of the local weight matrix B. |
| `layoutB` | `LayoutB` | Shape and strides of weight matrix B for computing block offsets. |
| `ptrWC` | `uint8_t*` | Workspace address for staging grouped matrix multiplication results for AllToAllV. |
| `layoutWC` | `LayoutWC` | Shape and strides of intermediate result C for computing block offsets. |
| `smPtr` | `uint8_t*` | Base address of symmetric memory for data exchanged across ranks. |
| `layoutC` | `LayoutC` | Shape and strides of result matrix C for computing block offsets. |
| `rankSize` | `uint32_t` | Total number of ranks participating in this operation (RankSize). |
| `ptrC` | `uint8_t*` | Write address of the matrix multiplication result C. |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp#L58)

Fields with matching names and types have the same meaning as in the table above. These include `problemShape`, `localExpertNum`, `layoutA`, `layoutB`, `layoutWC`, `layoutC`, and `rankSize`.

| Field | Type and Default | Description |
| --- | --- | --- |
| `globalTokensPerExpert` | `GM_ADDR` | INT32 count table of shape `[RankSize, RankSize × localExpertNum]`. Each column represents a global expert. Summing along the first dimension gives that expert's compute row count. |
| `ptrA` | `GM_ADDR` | Base address of the left operand A. |
| `ptrB` | `GM_ADDR` | Base address of the local weight matrix B. |
| `ptrWC` | `GM_ADDR` | Workspace address for staging grouped matrix multiplication results for AllToAllV. |
| `smPtr` | `GM_ADDR` | Base address of symmetric memory for data exchanged across ranks. |
| `ptrC` | `GM_ADDR` | Write address of the matrix multiplication result C. |

## Example

This device-side snippet uses the component types and settings from the example. `params` is a prepared `Kernel::Params` object.

```cpp
// Exchange expert products according to the token distribution for small batches.
using Kernel = Catccos::DGemm::Kernel::GroupedMatmulAlltoAllvSmallM<
    BlockMmad, void, BlockScheduler, TensorC>;

Kernel op;
op(params);
```

- [`grouped_matmul_alltoallv_small_m`](../../../../../examples/grouped_matmul_alltoallv_small_m/README_en.md) · [`grouped_matmul_alltoallv_small_m_device.h`](../../../../../examples/grouped_matmul_alltoallv_small_m/grouped_matmul_alltoallv_small_m_device.h#L43)

**Direct dependencies** · [Cross-Rank Tile Transfers](../../comm/tile/tile_remote_copy.md)

## Constraints

- `globalTokensPerExpert` must cover all source ranks and global experts, with shape `[RankSize, RankSize × localExpertNum]`. Allocate `ptrWC` according to `layoutWC` for intermediate results.
- The total UB buffer size `BUFFER_NUM × COMPUTE_LENGTH × sizeof(ElementC)` must not exceed `ArchTag::UB_SIZE`.
