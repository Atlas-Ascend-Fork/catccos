# FixpipeBlockMmad (Async Writeback)

[简体中文](../../../../zh/api/dgemm/block/block_mmad_preload_async_fixpipe.md)

> [Source](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Prefetches blocks and writes results asynchronously for Dispatch GMM Dequant SwiGLU on Atlas A2 and Atlas A3.

**Operators** Dispatch GMM Dequant SwiGLU · **Model** MoE

**Inheritance** `FixpipeBlockMmad` is a struct template with no explicit base class. Its `SynchronizeBlock()` runs remaining prefetched tasks before changing compute phases.

## API Index

| API | Description |
| --- | --- |
| [`SyncFlagFunc`](#syncflagfunc) | Calls `SetFlag` then `WaitFlag` on the same event ID. |
| [`FixpipeBlockMmad`](#fixpipeblockmmad) | Allocates L1 and L0 buffers and initializes prefetch pipeline events. |
| [`FixpipeBlockMmad::operator()`](#fixpipeblockmmadoperator) | Prefetches K slices and runs the oldest multiply-accumulate task when the queue fills. Call `SynchronizeBlock()` at the end to process remaining slices. |
| [`SynchronizeBlock`](#synchronizeblock) | Processes remaining L1 tiles in prefetch order, performs multiply-accumulate, and starts result writeback. |

## Template Parameters

### [`FixpipeBlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L37)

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

### `SyncFlagFunc`

**Source** [`block_mmad_preload_async_fixpipe.hpp` L31](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L31)

### Description

Calls `SetFlag` then `WaitFlag` on the same event ID.

### Declaration

```cpp
template <AscendC::HardEvent event>
__aicore__ inline void SyncFlagFunc(int32_t eventID);
```

### Parameters

`event` is an `AscendC::HardEvent` value specifying the two pipelines to synchronize.

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `eventID` | `int32_t` | Event ID for pipeline synchronization within the core. |

### Constraints

`event` must match the dependent pipelines. `eventID` must be free of conflicts on this core.

### Example

```cpp
// Wait for the MatMul pipeline to release the L0 buffer on this core.
Catccos::DGemm::Block::SyncFlagFunc<AscendC::HardEvent::M_MTE1>(eventID);
```

### `FixpipeBlockMmad`

**Source** [`block_mmad_preload_async_fixpipe.hpp` L118](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L118)

### Description

Allocates L1 and L0 buffers and initializes prefetch pipeline events.

### Declaration

```cpp
CATLASS_DEVICE FixpipeBlockMmad(Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag>&` | UB, L1, and pipeline resources available to this core. |
| `l1BufAddrStart` | `uint32_t = 0` | Starting byte offset in this core's L1 buffer. |

### Constraints

The compute block uses this core's `resource`. Buffers at each level must accommodate the configured tile sizes and pipeline stages.

### Example

```cpp
// Initialize core resources with the device-selected FixpipeBlockMmad type before the compute loop.
BlockMmad blockMmad(resource);
```

### `FixpipeBlockMmad::operator()`

**Source** [`block_mmad_preload_async_fixpipe.hpp` L149](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L149)

### Description

Prefetches K slices and runs the oldest multiply-accumulate task when the queue fills. Call `SynchronizeBlock()` at the end to process remaining slices.

### Declaration

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<uint64_t> const& gmBlockS,
    Catlass::layout::VectorLayout const& layoutScale, GemmCoord const& actualShape,
    Callback&& callback = Callback{});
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
| `gmBlockS` | `AscendC::GlobalTensor<uint64_t> const&` | Per-output-channel dequantization scales in GM. Read only when `ElementA` is `int8_t`. |
| `layoutScale` | `Catlass::layout::VectorLayout const&` | Scale vector layout. Reads scales for the current block's valid output columns. |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`, three `uint32_t` values. Actual extents to process. The last block may be smaller than a full block. |
| `callback` | `Callback&& = Callback{}` | Saved with the last K slice and called after the block issues its writeback instruction. |

### Constraints

Keep the callback and inputs valid while prefetched tasks use them. Call `SynchronizeBlock()` after the final block.

### Example

```cpp
// Submit this block's multiply-accumulate task and writeback callback.
blockMmad(
    gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, gmBlockS, layoutScale, actualShape,
    callback);
```

### `SynchronizeBlock`

**Source** [`block_mmad_preload_async_fixpipe.hpp` L223](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L223)

### Description

Processes remaining L1 tiles in prefetch order, performs multiply-accumulate, and starts result writeback.

### Declaration

```cpp
CATLASS_DEVICE void SynchronizeBlock();
```

### Parameters

No explicit parameters.

### Constraints

Processes only this object's remaining prefetched tasks. Synchronize cores before other cores consume results.

### Example

```cpp
// Run the remaining queued multiply-accumulate tasks after submitting the last block.
blockMmad.SynchronizeBlock();
```

## Examples and Source Code

- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README_en.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
