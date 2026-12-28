# FixpipeBlockMmad (Preload)

[简体中文](../../../../zh/api/dgemm/block/block_mmad_preload_fixpipe.md)

> [Source](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that prefetches the next block during MatMul and writes results through Fixpipe.

**Operators** MatMul with prefetching · **Model** General

**Inheritance** `FixpipeBlockMmad` is a struct template with no explicit base class. This implementation controls prefetching through the next block's tensors and shape.

## API Index

| API | Description |
| --- | --- |
| [`FixpipeBlockMmad`](#fixpipeblockmmad) | Initializes buffers and events to prefetch A and B and write back dequantized results. |
| [`FixpipeBlockMmad::operator()`](#fixpipeblockmmadoperator) | Computes the current matrix block and prefetches inputs using the next block's information. |

## Template Parameters

### [`FixpipeBlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp#L29)

```cpp
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_>
struct FixpipeBlockMmad;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | Policy type selecting the architecture, pipeline depth, and specialization. |
| `L1TileShape_` | `class` | `[M, N, K]` of a MatMul tile in L1. |
| `L0TileShape_` | `class` | `[M, N, K]` of one multiply-accumulate tile in L0. |
| `AType_` | `class` | Type of left matrix A. |
| `BType_` | `class` | Type of right matrix B. |
| `CType_` | `class` | Element type and layout of output C. Requires `Catlass::layout::RowMajor`. |

## API Reference

### `FixpipeBlockMmad`

**Source** [`block_mmad_preload_fixpipe.hpp` L104](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp#L104)

### Description

Initializes buffers and events to prefetch A and B and write back dequantized results.

### Declaration

```cpp
CATLASS_DEVICE FixpipeBlockMmad(
    Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `l1BufAddrStart` | `uint32_t = 0` | Starting byte offset in this core's L1 buffer. |

### Constraints

The compute block uses this core's `resource`. Buffers at each level must accommodate the configured tile sizes and pipeline stages.

### Example

```cpp
// Construct the prefetch block with this core's resources before MatMul. BlockMmad is the selected FixpipeBlockMmad type.
BlockMmad blockMmad(resource);
```

### `FixpipeBlockMmad::operator()`

**Source** [`block_mmad_preload_fixpipe.hpp` L147](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp#L147)

### Description

Computes the current matrix block and prefetches inputs using the next block's information.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementScale> const& gmBlockS,
    Catlass::layout::VectorLayout const& layoutScale,
    AscendC::GlobalTensor<ElementA> const& gmNextBlockA,
    AscendC::GlobalTensor<ElementB> const& gmNextBlockB, GemmCoord const& actualShape,
    GemmCoord const& actualShapeNext, bool isFirstBlock, bool hasNextBlock);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmBlockA` | `AscendC::GlobalTensor<ElementA> const&` | Current input block of left matrix A. |
| `layoutA` | `LayoutA const&` | Layout of A used to locate the current M and K subblock. |
| `gmBlockB` | `AscendC::GlobalTensor<ElementB> const&` | Current input block of right matrix B. |
| `layoutB` | `LayoutB const&` | Layout of B used to locate the current K and N subblock. |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | Starting GM write address for the current result block C. |
| `layoutC` | `LayoutC const&` | Row-major layout of C providing the writeback stride. |
| `gmBlockS` | `AscendC::GlobalTensor<ElementScale> const&` | Per-output-channel dequantization scales in GM. |
| `layoutScale` | `Catlass::layout::VectorLayout const&` | Scale vector layout. Reads scales for the current block's valid output columns. |
| `gmNextBlockA` | `AscendC::GlobalTensor<ElementA> const&` | Prefetch origin for the next block of A. |
| `gmNextBlockB` | `AscendC::GlobalTensor<ElementB> const&` | Prefetch origin for the next block of B. |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `actualShapeNext` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents of the next block. |
| `isFirstBlock` | `bool` | Pass `true` for the first block to load its first K slice. Later blocks reuse prefetched data. |
| `hasNextBlock` | `bool` | Pass `true` when another block follows to prefetch its first K slice during this block's last K iteration. |

### Constraints

Set `hasNextBlock` only when the next block's inputs and shape are valid. C must be row-major.

### Example

```cpp
// Compute this block and schedule prefetching for the next block's valid extents.
blockMmad(
    gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, gmBlockS, layoutScale, gmNextBlockA,
    gmNextBlockB, actualShape, actualShapeNext, isFirstBlock, hasNextBlock);
```

Referenced by · [AllGather MatMul Dequant](../kernel/allgather_matmul_dequant.md)
