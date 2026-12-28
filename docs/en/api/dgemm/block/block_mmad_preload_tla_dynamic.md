# BlockMmadTlaDynamic

[简体中文](../../../../zh/api/dgemm/block/block_mmad_preload_tla_dynamic.md)

> [Source](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

A generic block template that prefetches the next matrix block using actual block shapes and performs multiply-accumulate.

**Operators** Shallow-fusion MatMul AllReduce, MatMul ReduceScatter · **Model** Dense

**Inheritance** `BlockMmadTlaDynamic` is partially specialized for `MmadAtlasA2Preload`. No explicit base class. The primary template rejects unsupported policies.

## API Index

| API | Description |
| --- | --- |
| [`BlockMmadTlaDynamic`](#blockmmadtladynamic) | Allocates core buffers for the supplied L1 tile shape and initializes prefetch pipeline events. |
| [`BlockMmadTlaDynamic::operator()`](#blockmmadtladynamicoperator) | Performs MatMul for this round's actual shape and prefetches the next block. |

## Template Parameters

### [`BlockMmadTlaDynamic`](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp#L28)

```cpp
template <
    class DispatchPolicy, class ElementA, class ElementB, class ElementC, class ElementBias, class TileCopy,
    class TileMmad =
        Gemm::Tile::TileMmadTla<typename DispatchPolicy::ArchTag, ElementA, typename TileCopy::LayoutTagL1A> >
struct BlockMmadTlaDynamic;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `DispatchPolicy` | `class` | This file implements the `MmadAtlasA2Preload<ENABLE_UNIT_FLAG_, ENABLE_SHUFFLE_K_>` specialization. |
| `ElementA` | `class` | Tensor type for left matrix A providing `Element` and `Layout`. |
| `ElementB` | `class` | Tensor type for right matrix B providing `Element` and `Layout`. |
| `ElementC` | `class` | Tensor type for output C. Requires row-major layout. |
| `ElementBias` | `class` | Reserved bias type. This specialization's `operator()` takes no bias tensor. |
| `TileCopy` | `class` | Copy implementation for one compute block. Specifies the memory levels used by inputs and results. |
| `TileMmad` | `class = Gemm::Tile::TileMmadTla<typename DispatchPolicy::ArchTag, ElementA, typename TileCopy::LayoutTagL1A>` | Tile template performing one matrix multiply-accumulate. |

## API Reference

### `BlockMmadTlaDynamic`

**Source** [`block_mmad_preload_tla_dynamic.hpp` L86](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp#L86)

### Description

Allocates core buffers for the supplied L1 tile shape and initializes prefetch pipeline events.

### Declaration

```cpp
CATLASS_DEVICE BlockMmadTlaDynamic(
    GemmCoord const& l1TileShape_, Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `l1TileShape_` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. MatMul block size processed at a time in L1. |
| `resource` | `Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `l1BufAddrStart` | `uint32_t = 0` | Starting byte offset in this core's L1 buffer. |

### Constraints

The compute block uses this core's `resource`. Buffers at each level must accommodate the configured tile sizes and pipeline stages.

### Example

```cpp
// Initialize core resources with the device-selected BlockMmadTlaDynamic type before the compute loop.
BlockMmad blockMmad(l1TileShape, resource);
```

### `BlockMmadTlaDynamic::operator()`

**Source** [`block_mmad_preload_tla_dynamic.hpp` L146](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp#L146)

### Description

Performs MatMul for this round's actual shape and prefetches the next block.

### Declaration

```cpp
template <class TensorA, class TensorB, class TensorC>
CATLASS_DEVICE void operator()(
    TensorA& tensorA, TensorB& tensorB, TensorC& tensorC, TensorA& tensorNextA,
    TensorB& tensorNextB, GemmCoord const& actualShape, GemmCoord const& actualShapeNext,
    bool isFirstBlock, bool hasNextBlock);
```

### Parameters

**Template Parameters** `TensorA`, `TensorB`, and `TensorC` are deduced from the A, B, and C tensor arguments. The next block must use the same A and B types as the current block.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `tensorA` | `TensorA&` | Current input block of left matrix A. |
| `tensorB` | `TensorB&` | Current input block of right matrix B. |
| `tensorC` | `TensorC&` | Writeback location for result C. |
| `tensorNextA` | `TensorA&` | Prefetch origin for the next block of A. |
| `tensorNextB` | `TensorB&` | Prefetch origin for the next block of B. |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `actualShapeNext` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents of the next block. |
| `isFirstBlock` | `bool` | Pass `true` for the first block to load its first K slice. Later blocks reuse prefetched data. |
| `hasNextBlock` | `bool` | Pass `true` when another block follows to prefetch its first K slice during this block's last K iteration. |

### Constraints

Pass actual shapes for the current and prefetched blocks. C must be row-major. Disable prefetching for the last block.

### Example

```cpp
// Compute this block and schedule prefetching for the next block's valid extents.
blockMmad(
    tensorA, tensorB, tensorC, tensorNextA, tensorNextB, actualShape, actualShapeNext, isFirstBlock,
    hasNextBlock);
```

## Examples and Source Code

- [`matmul_allreduce_shallow_fusion`](../../../../../examples/matmul_allreduce_shallow_fusion/README_en.md) · [`matmul_allreduce_shallow_fusion_device.h`](../../../../../examples/matmul_allreduce_shallow_fusion/matmul_allreduce_shallow_fusion_device.h)
- [`matmul_reduce_scatter_shallow_fusion`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/README_en.md) · [`matmul_reduce_scatter_shallow_fusion_device.h`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/matmul_reduce_scatter_shallow_fusion_device.h)
