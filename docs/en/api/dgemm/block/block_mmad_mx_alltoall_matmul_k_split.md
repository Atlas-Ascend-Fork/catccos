# BlockMmadMxAllToAllMatmulKSplit / BlockMmadBf16AllToAllMatmulKSplit

[简体中文](../../../../zh/api/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.md)

> [Source](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Performs block multiply-accumulate over K slices for AllToAll MatMul on Ascend 950PR&950DT series products.

**Operators** AllToAll MatMul Split K · **Model** Dense

**Inheritance** `BlockMmadMxAllToAllMatmulKSplit` is an independent class template with no explicit base class. `BlockMmadBf16AllToAllMatmulKSplit<BaseMmad>` publicly inherits `BaseMmad` and uses it for BF16 multiply-accumulate.

## API Index

| API | Description |
| --- | --- |
| [`GetSourceTensor`](#getsourcetensor) | Gets the selected source tensor from contiguous storage or a per-rank list. |
| [`SourceRank`](#sourcerank) | Gets the source rank for this K slice. |
| [`SourceKOffset`](#sourcekoffset) | Converts a logical K index to its physical offset for the source rank in the full K dimension. |
| [`BlockMmadMxAllToAllMatmulKSplit::InvalidateCachedA`](#blockmmadmxalltoallmatmulksplitinvalidatecacheda) | With L1 residency enabled, clears A's cached address and coordinates to reload it at the next computation. |
| [`BlockMmadMxAllToAllMatmulKSplit::RestoreStatus`](#blockmmadmxalltoallmatmulksplitrestorestatus) | Clears cache flags for A and B and resets both MX scale L1 buffer indices to zero. |
| [`BlockMmadMxAllToAllMatmulKSplit`](#blockmmadmxalltoallmatmulksplit) | Allocates core buffers for MX data and scales and initializes pipeline events. |
| [`BlockMmadMxAllToAllMatmulKSplit::operator()`](#blockmmadmxalltoallmatmulksplitoperator) | Updates the MatMul result with the current source's K slice. Flags control initialization and writeback. |
| [`BlockMmadBf16AllToAllMatmulKSplit`](#blockmmadbf16alltoallmatmulksplit) | Initializes the underlying MatMul object for BF16 slices with the current core's resources. |
| [`BlockMmadBf16AllToAllMatmulKSplit::operator()`](#blockmmadbf16alltoallmatmulksplitoperator) | Traverses K slices by source rank, accumulates in FP32, and writes BF16 results once after processing all slices. |

## Template Parameters

### [`BlockMmadMxAllToAllMatmulKSplit`](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L73)

```cpp
template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_ = void,
    class TileCopy_ = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        typename DispatchPolicy_::ArchTag, ElementA_, Catlass::layout::RowMajor, ElementB_, Catlass::layout::RowMajor,
        float8_e8m0_t, decltype(tla::MakeMxScaleLayout<float8_e8m0_t, Catlass::layout::RowMajor, false>(0U, 0U)),
        float8_e8m0_t, decltype(tla::MakeMxScaleLayout<float8_e8m0_t, Catlass::layout::RowMajor, true>(0U, 0U)),
        ElementC_, Catlass::layout::RowMajor, ElementBias_>,
    class TileMmad_ = Catlass::Gemm::Tile::TileMmadTla<
        typename DispatchPolicy_::ArchTag, ElementA_, typename TileCopy_::LayoutTagL1A>>
struct BlockMmadMxAllToAllMatmulKSplit;
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | Policy type selecting the architecture, pipeline depth, and specialization. |
| `L1TileShape_` | `class` | L1 tile `[M, N, K]`. K must be a multiple of 64. |
| `L0TileShape_` | `class` | L0 tile `[M, N, K]`. M and N must match L1. K must be a multiple of 64 and no larger than L1 K. |
| `ElementA_` | `class` | Type of left matrix A. |
| `ElementB_` | `class` | Type of right matrix B. |
| `ElementC_` | `class` | Type of MatMul result C. |
| `ElementBias_` | `class = void` | Bias element type, default `void`. `TileCopy_::HAS_BIAS` determines whether bias is enabled. |
| `TileCopy_` | `class`, defaulting to `PackedMxTileCopyTla` above | Copy implementation for one compute block. Specifies the memory levels used by inputs and results. |
| `TileMmad_` | `class = Catlass::Gemm::Tile::TileMmadTla< typename DispatchPolicy_::ArchTag, ElementA_, typename TileCopy_::LayoutTagL1A>` | Tile template performing one matrix multiply-accumulate. |

### [`BlockMmadBf16AllToAllMatmulKSplit`](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L754)

```cpp
template <class BaseMmad>
class BlockMmadBf16AllToAllMatmulKSplit : public BaseMmad { /* See members below. */ };
```

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `BaseMmad` | `class` | Base MatMul implementation. Enable UnitFlag, disable bias and L1 residency, and accumulate in FP32. A and B must have equal L1 stage counts of at least 2. |

## API Reference

### `GetSourceTensor`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L38](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L38) · [L44](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L44)

### Description

Gets the selected source tensor from contiguous storage or a per-rank list.

### Declaration

```cpp
template <class Element>
CATLASS_DEVICE auto GetSourceTensor(
    AscendC::GlobalTensor<Element>& contiguous, uint32_t rank, uint64_t rankElements);
template <class Sources>
CATLASS_DEVICE auto GetSourceTensor(Sources& sources, uint32_t rank, uint64_t rankElements);
```

### Parameters

`Element` is the contiguous tensor's element type. `Sources` is the per-rank accessor type.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `contiguous` | `AscendC::GlobalTensor<Element>&` | GM tensor stored contiguously by source rank. Returns the view at offset `rank × rankElements`. |
| `rank` | `uint32_t` | Source rank ID of this slice. |
| `rankElements` | `uint64_t` | Number of elements per source slice. |
| `sources` | `Sources&` | Object providing per-rank addressing. This overload returns `sources.ForRank(rank, rankElements)`. |

### Constraints

For contiguous storage, `rankElements` counts elements per rank. Per-rank storage objects must implement `ForRank`.

### Example

```cpp
// Get the slice of A for this source rank.
auto part = Catccos::DGemm::Block::GetSourceTensor(gmAStage, rank, rankElements);
```

### `SourceRank`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L50](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L50) · [L56](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L56)

### Description

Gets the source rank for this K slice.

### Declaration

```cpp
template <class Element>
CATLASS_DEVICE uint32_t SourceRank(AscendC::GlobalTensor<Element>&, uint32_t index);
template <class Sources>
CATLASS_DEVICE uint32_t SourceRank(Sources& sources, uint32_t index);
```

### Parameters

`Element` is the contiguous tensor's element type. `Sources` is the source mapping type.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| *(unused)* | `AscendC::GlobalTensor<Element>&` | Reserved overload parameter. The function body does not reference it by name. |
| `index` | `uint32_t` | Logical source index. Contiguous storage returns the index directly. Other storage returns `sources.SourceRank(index)`. |
| `sources` | `Sources&` | Object mapping logical slice indices to source ranks through `SourceRank`. |

### Constraints

`index` must identify a valid logical source. Per-rank objects must implement `SourceRank`.

### Example

```cpp
// Find the actual source rank before multiplying and accumulating a slice.
auto src = Catccos::DGemm::Block::SourceRank(gmAStage, index);
```

### `SourceKOffset`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L62](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L62) · [L68](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L68)

### Description

Converts a logical K index to its physical offset for the source rank in the full K dimension.

Returns `index` for contiguous storage. With source mapping, returns `SourceRank(sources, index / localK) × localK + index % localK`.

### Declaration

```cpp
template <class Element>
CATLASS_DEVICE uint32_t SourceKOffset(AscendC::GlobalTensor<Element>&, uint32_t index, uint32_t);
template <class Sources>
CATLASS_DEVICE uint32_t SourceKOffset(Sources& sources, uint32_t index, uint32_t localK);
```

### Parameters

`Element` is the contiguous tensor's element type. `Sources` is the source mapping type.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| *(unused)* | `AscendC::GlobalTensor<Element>&` | Reserved overload parameter. The function body does not reference it by name. |
| `index` | `uint32_t` | Logical index in the full K dimension including the offset within the slice. |
| *(unused)* | `uint32_t` | Reserved overload parameter. The function body does not reference it by name. |
| `sources` | `Sources&` | Object mapping logical slice indices to source ranks through `SourceRank`. |
| `localK` | `uint32_t` | Valid K length per source slice. For scale mapping, use the number of scale groups per slice. Must be positive. |

### Constraints

When using a mapping table, `localK` must be positive. For MX scales, pass the group count per rank.

### Example

```cpp
// Map A's logical K position to the corresponding row of B.
auto rowB = Catccos::DGemm::Block::SourceKOffset(gmAStage, index, localK);
```

### `BlockMmadMxAllToAllMatmulKSplit::InvalidateCachedA`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L185](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L185)

### Description

With L1 residency enabled, clears A's cached address and coordinates to reload it at the next computation.

### Declaration

```cpp
CATLASS_DEVICE void InvalidateCachedA();
```

### Parameters

No explicit parameters.

### Constraints

Call when A is resident and data at the same address has changed. The producer must separately ensure the new data is readable.

### Example

```cpp
// Avoid reusing A from the last round after rotating receive slots.
blockMmad.InvalidateCachedA();
```

### `BlockMmadMxAllToAllMatmulKSplit::RestoreStatus`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L196](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L196)

### Description

Clears cache flags for A and B and resets both MX scale L1 buffer indices to zero.

### Declaration

```cpp
CATLASS_DEVICE void RestoreStatus();
```

### Parameters

No explicit parameters.

### Constraints

Resets reuse state only. Synchronize cores and ranks separately.

### Example

```cpp
// Clear cache records before switching matrices and scales.
blockMmad.RestoreStatus();
```

### `BlockMmadMxAllToAllMatmulKSplit`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L208](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L208)

### Description

Allocates core buffers for MX data and scales and initializes pipeline events.

### Declaration

```cpp
CATLASS_DEVICE BlockMmadMxAllToAllMatmulKSplit(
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
// Initialize core resources with the device-selected BlockMmadMxAllToAllMatmulKSplit type before the compute loop.
BlockMmad blockMmad(resource);
```

### `BlockMmadMxAllToAllMatmulKSplit::operator()`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L304](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L304)

### Description

Updates the MatMul result with the current source's K slice. Flags control initialization and writeback.

### Declaration

```cpp
template <
    class TensorB, class TensorC, class TensorMxScaleB, class TensorBias = Catlass::EmptyClass,
    class SourcesA, class SourcesScaleA>
CATLASS_DEVICE void operator()(
    SourcesA& gmAStage, SourcesScaleA& gmMxScaleAStage, TensorB& tensorB, TensorC& tensorC,
    GemmCoord const& actualShape, uint32_t blockMOffset, uint32_t commRows, uint32_t localK,
    int64_t alignedLocalK, uint32_t localScaleK, uint32_t alignedLocalScaleK,
    TensorMxScaleB const& tensorMxScaleB, TensorBias const& tensorBias = {},
    bool initAccumulator = true, bool storeResult = true, bool finalMmad = true);
```

### Parameters

`TensorB`, `TensorC`, and `TensorMxScaleB` describe the right matrix, output, and right matrix scales. `TensorBias` defaults to `Catlass::EmptyClass`. `SourcesA` and `SourcesScaleA` provide A and its scales for each source.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `gmAStage` | `SourcesA&` | Slices of A from all source ranks in the current communication slot. |
| `gmMxScaleAStage` | `SourcesScaleA&` | MX scales for each slice of A in the current communication slot. |
| `tensorB` | `TensorB&` | Current input block of right matrix B. |
| `tensorC` | `TensorC&` | Writeback location for output matrix C. |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `blockMOffset` | `uint32_t` | Row offset of the current compute block along M. |
| `commRows` | `uint32_t` | Rows occupied by each source slice in the current communication slot. |
| `localK` | `uint32_t` | Valid K length per source slice. Must be positive. |
| `alignedLocalK` | `int64_t` | Padded row stride of the A slice in elements. |
| `localScaleK` | `uint32_t` | Valid MX scale groups along K per source slice. |
| `alignedLocalScaleK` | `uint32_t` | Padded scale group count. Scale regions for adjacent sources start `commRows × alignedLocalScaleK` scale elements apart. |
| `tensorMxScaleB` | `TensorMxScaleB const&` | MX scales for right matrix B. |
| `tensorBias` | `TensorBias const& = {}` | Bias added per output column. |
| `initAccumulator` | `bool = true` | Whether to initialize the accumulator at the start of this slice. |
| `storeResult` | `bool = true` | If `true`, writes accumulators from L0C to `tensorC`. |
| `finalMmad` | `bool = true` | Marks the final multiply-accumulate slice. With `ENABLE_UNIT_FLAG`, only the last MMAD of this slice uses `0b11`. All others use `0b10`. |

### Constraints

`localK` must be positive. Each source's valid K length and actual receive buffer stride must match the slice configuration.

### Example

```cpp
// Accumulate this source's K slice with MX scales.
blockMmad(
    gmAStage, gmMxScaleAStage, tensorB, tensorC, actualShape, blockMOffset, commRows, localK,
    alignedLocalK, localScaleK, alignedLocalScaleK, tensorMxScaleB, tensorBias, initAccumulator,
    storeResult, finalMmad);
```

### `BlockMmadBf16AllToAllMatmulKSplit`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L770](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L770)

### Description

Initializes the underlying MatMul object for BF16 slices with the current core's resources.

### Declaration

```cpp
CATLASS_DEVICE explicit BlockMmadBf16AllToAllMatmulKSplit(Catlass::Arch::Resource<ArchTag>& resource);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |

### Constraints

The compute block uses this core's `resource`. Buffers at each level must accommodate the configured tile sizes and pipeline stages.

### Example

```cpp
// Initialize core resources with the device-selected BlockMmadBf16AllToAllMatmulKSplit type before the compute loop.
BlockMmad blockMmad(resource);
```

### `BlockMmadBf16AllToAllMatmulKSplit::operator()`

**Source** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L775](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L775)

### Description

Traverses K slices by source rank, accumulates in FP32, and writes BF16 results once after processing all slices. `shape.k()` should be a multiple of `localK`.

### Declaration

```cpp
template <class TensorB, class TensorC, class SourcesA>
CATLASS_DEVICE void operator()(
    SourcesA& recvA, TensorB& tensorB, TensorC& tensorC, const Catlass::GemmCoord& shape,
    uint32_t row, uint32_t recvRows, uint32_t localK);
```

### Parameters

`TensorB` and `TensorC` are the right matrix and output tensor types. `SourcesA` represents the received slices of the left matrix.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `recvA` | `SourcesA&` | Received data for the current source. |
| `tensorB` | `TensorB&` | Current input block of right matrix B. |
| `tensorC` | `TensorC&` | Writeback location for output matrix C. |
| `shape` | `const Catlass::GemmCoord&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `row` | `uint32_t` | Starting row of this block in the receive region. |
| `recvRows` | `uint32_t` | Rows occupied by each source slice in the current receive region. |
| `localK` | `uint32_t` | Valid K length per source slice. Must be positive. |

### Constraints

`localK` must be positive. Each source's valid K length and actual receive buffer stride must match the slice configuration.

### Example

```cpp
// Traverse received BF16 slices and write back the accumulated result.
blockMmad(recvA, tensorB, tensorC, shape, row, recvRows, localK);
```

## Examples and Source Code

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README_en.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h)
- [`ascend950_mxfp8_alltoall_matmul_split_k_urma`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README_en.md) · [`ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h)
