# BlockCommSchedulerAllToAllVGmm

[简体中文](../../../../zh/api/comm/block/comm_block_scheduler_alltoallv_gmm.md)

> [Source](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Assigns input transfers based on the token count of each expert.

**Operators** AllToAllV GMM, Dispatch GMM · **Model** MoE

**Inheritance** `BlockCommSchedulerAllToAllVGmm` is a non-template struct in `Catlass::Gemm::Block`. No explicit base class.

## API Index

| API | Description |
| --- | --- |
| [`BlockCommSchedulerAllToAllVGmm`](#blockcommscheduleralltoallvgmm) | Assigns expert inputs by source rank and computes the starting receive row for each expert. |
| [`GetCommLoops`](#getcommloops) | Returns the number of EP tasks assigned to this core. |
| [`SetCommCore`](#setcommcore) | Sets the core ID and core count for this round's transfers. |
| [`GetBlockOffset`](#getblockoffset) | Returns `[coreIdx + commIdx × coreNum, 0]`. The first coordinate identifies the EP rank for this round. |
| [`GetCumsumForMMAIV`](#getcumsumformmaiv) | Computes inclusive token prefix sums over source ranks for each local expert. |
| [`UpdateLocalExpertIdx`](#updatelocalexpertidx) | Records the current local expert ID. |
| [`GetLocalExpertIdx`](#getlocalexpertidx) | Returns the current local expert ID. |
| [`UpdatePrevGroupSum`](#updateprevgroupsum) | Updates the cumulative row count for previous expert groups. |
| [`UpdateSrcPrevSum`](#updatesrcprevsum) | Updates cumulative row counts per source. |
| [`GetPrevGroupSum`](#getprevgroupsum) | Returns the rows already processed for previous groups. |
| [`GetSrcPrevSum`](#getsrcprevsum) | Returns the rows already processed for previous sources. |
| [`GetRemapperDst`](#getremapperdst) | Builds the coordinate mapping for the destination matrix. |
| [`RemapActualBlockShape`](#remapactualblockshape) | Looks up the current EP rank and local expert and returns the valid shape `[token count, K]`. |

## API Reference

### `BlockCommSchedulerAllToAllVGmm`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L56](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L56) · `Catlass::Gemm::Block`

### Description

Assigns expert inputs by source rank and computes the starting receive row for each expert.

### Declaration

```cpp
BlockCommSchedulerAllToAllVGmm(
    uint32_t rank_, uint32_t rankSize_, int32_t expertPerRank_, int32_t EP_, GemmCoord problemShape_,
    uint32_t coreIdx_, uint32_t coreNum_, AscendC::GlobalTensor<int32_t>& tokenPerExpert_,
    AscendC::GlobalTensor<int32_t>& cumsumMM_, Arch::Resource<ArchTag> const& resource);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rank_` | `uint32_t` | Zero-based local rank ID in the current communication group. |
| `rankSize_` | `uint32_t` | Total number of ranks (`RankSize`). |
| `expertPerRank_` | `int32_t` | Number of local experts per rank. |
| `EP_` | `int32_t` | Number of expert-parallel ranks. |
| `problemShape_` | `GemmCoord` | MatMul shape `[M, N, K]` as three `uint32_t` values. This scheduler uses K as the valid column count. |
| `coreIdx_` | `uint32_t` | Zero-based logical ID of a participating core. |
| `coreNum_` | `uint32_t` | Number of participating logical cores, used as the loop stride. |
| `tokenPerExpert_` | `AscendC::GlobalTensor<int32_t>&` | Token counts indexed by source rank, destination EP rank, and local expert ID. |
| `cumsumMM_` | `AscendC::GlobalTensor<int32_t>&` | Token prefix sums for local experts, shaped `[EP, expertPerRank]`. |
| `resource` | `Arch::Resource<ArchTag> const&` | UB, L1, and pipeline resources available to this core. |

### Constraints

`expertPerRank` and `EP` must be positive, with `coreIdx < coreNum`. The last core computes prefix sums. The constructor calls `AscendC::SyncAll<true>()`, so all participating cores must enter together.

### Example

```cpp
// Set up expert groups and cross-rank row offsets for this core.
Catlass::Gemm::Block::BlockCommSchedulerAllToAllVGmm scheduler(
    rank, rankSize, expertPerRank, ep, problemShape, coreIdx, coreNum, tokenPerExpert, cumsumMM, resource);
```

### `GetCommLoops`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L87](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L87) · `Catlass::Gemm::Block`

### Description

Returns the number of EP tasks assigned to this core.

### Declaration

```cpp
uint32_t GetCommLoops();
```

### Parameters

No explicit parameters.

### Constraints

Round count depends on this core's ID and the participating core count. Idle cores may have zero rounds.

### Example

```cpp
// Each core traverses only its assigned EP slices.
auto rounds = scheduler.GetCommLoops();
```

### `SetCommCore`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L102](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L102) · `Catlass::Gemm::Block`

### Description

Sets the core ID and core count for this round's transfers.

### Declaration

```cpp
void SetCommCore(uint32_t coreIdx_, uint32_t coreNum_);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `coreIdx_` | `uint32_t` | Zero-based logical ID of a participating core. |
| `coreNum_` | `uint32_t` | Number of participating logical cores, used as the loop stride. |

### Constraints

`coreIdx_` must be below the new core count. Call before querying tasks. Changing core IDs recalculates the starting position.

### Example

```cpp
// Switch to the dedicated transfer cores.
scheduler.SetCommCore(commCoreIdx, commCoreNum);
```

### `GetBlockOffset`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L116](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L116) · `Catlass::Gemm::Block`

### Description

Returns `[coreIdx + commIdx × coreNum, 0]`. The first coordinate identifies the EP rank for this round.

### Declaration

```cpp
MatrixCoord GetBlockOffset(uint32_t commIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `commIdx` | `uint32_t` | Zero-based communication round. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

`commIdx` must be below this core's `GetCommLoops()`. The first coordinate is an EP rank. Apply the mapping to get an element position.

### Example

```cpp
// Identify the EP slice for this round.
auto offset = scheduler.GetBlockOffset(commIdx);
```

### `GetCumsumForMMAIV`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L123](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L123) · `Catlass::Gemm::Block`

### Description

Computes inclusive token prefix sums over source ranks for each local expert.

### Declaration

```cpp
void GetCumsumForMMAIV(
    AscendC::GlobalTensor<int32_t>& tokenPerExpert, AscendC::GlobalTensor<int32_t>& result,
    Arch::Resource<ArchTag> const& resource);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `tokenPerExpert` | `AscendC::GlobalTensor<int32_t>&` | Token counts indexed by source rank, destination EP rank, and local expert ID. |
| `result` | `AscendC::GlobalTensor<int32_t>&` | Prefix sum output of shape `[EP, expertPerRank]`. |
| `resource` | `Arch::Resource<ArchTag> const&` | UB, L1, and pipeline resources available to this core. |

### Constraints

The last core already did this at construction. Repetition is usually unnecessary. Avoid concurrent writes to the start of UB while the computation uses it.

### Example

```cpp
// Only the designated core should rebuild the expert prefix sums.
if (coreIdx == coreNum - 1) {
    scheduler.GetCumsumForMMAIV(tokenPerExpert, cumsumMM, resource);
}
```

### `UpdateLocalExpertIdx`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L155](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L155) · `Catlass::Gemm::Block`

### Description

Records the current local expert ID.

### Declaration

```cpp
void UpdateLocalExpertIdx(int32_t localExpertIdx);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `localExpertIdx` | `int32_t` | Index of the local or specified expert. |

### Constraints

Use a local expert ID in `[0, expertPerRank)`. Update the starting row when switching experts.

### Example

```cpp
// Start processing the next local expert.
scheduler.UpdateLocalExpertIdx(localExpertIdx);
```

### `GetLocalExpertIdx`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L158](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L158) · `Catlass::Gemm::Block`

### Description

Returns the current local expert ID.

### Declaration

```cpp
int32_t GetLocalExpertIdx();
```

### Parameters

No explicit parameters.

### Constraints

Reads the last local ID set, initially 0. Do not use it directly as a global expert ID.

### Example

```cpp
// Get the current expert's local index.
auto expert = scheduler.GetLocalExpertIdx();
```

### `UpdatePrevGroupSum`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L161](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L161) · `Catlass::Gemm::Block`

### Description

Updates the cumulative row count for previous expert groups.

### Declaration

```cpp
void UpdatePrevGroupSum();
```

### Parameters

No explicit parameters.

### Constraints

The expert's prefix sums must be ready. Update once per completed expert to avoid double counting.

### Example

```cpp
// Advance the next group's starting row after completing this expert.
scheduler.UpdatePrevGroupSum();
```

### `UpdateSrcPrevSum`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L167](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L167) · `Catlass::Gemm::Block`

### Description

Updates cumulative row counts per source.

### Declaration

```cpp
void UpdateSrcPrevSum(uint32_t rows);
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `rows` | `uint32_t` | Valid rows to process. |

### Constraints

Pass only newly added valid rows in `rows`. Exclude previously counted rows.

### Example

```cpp
// Skip tokens already sent or read.
scheduler.UpdateSrcPrevSum(actualShape.row());
```

### `GetPrevGroupSum`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L170](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L170) · `Catlass::Gemm::Block`

### Description

Returns the rows already processed for previous groups.

### Declaration

```cpp
int32_t GetPrevGroupSum();
```

### Parameters

No explicit parameters.

### Constraints

Measured in rows. Update the total for the current expert before switching experts.

### Example

```cpp
// Get the total rows occupied by preceding experts.
auto groupBegin = scheduler.GetPrevGroupSum();
```

### `GetSrcPrevSum`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L173](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L173) · `Catlass::Gemm::Block`

### Description

Returns the rows already processed for previous sources.

### Declaration

```cpp
int32_t GetSrcPrevSum();
```

### Parameters

No explicit parameters.

### Constraints

Returns rows, initially including slices preceding the local rank. Accumulate actual row counts after each batch.

### Example

```cpp
// Find the starting input row for this batch.
auto row = scheduler.GetSrcPrevSum();
```

### `GetRemapperDst`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L203](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L203) · `Catlass::Gemm::Block`

### Description

Builds the coordinate mapping for the destination matrix.

### Declaration

```cpp
const RemapperDst GetRemapperDst();
```

### Parameters

No explicit parameters.

### Constraints

The mapping stores a scheduler pointer. Update the current expert ID and prefix sums before applying it.

### Example

```cpp
// Locate the expert slice in the MatMul input.
auto remapperDst = scheduler.GetRemapperDst();
auto rowOffset = remapperDst(offset);
```

### `RemapActualBlockShape`

**Source** [`comm_block_scheduler_alltoallv_gmm.hpp` L206](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L206) · `Catlass::Gemm::Block`

### Description

Looks up the current EP rank and local expert and returns the valid shape `[token count, K]`.

### Declaration

```cpp
MatrixCoord RemapActualBlockShape(MatrixCoord const& blockOffset, RemapperDst const& remapperDst) const;
```

### Parameters

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[EP rank, 0]`, two `uint32_t` values from `GetBlockOffset`. |
| `remapperDst` | `RemapperDst const&` | Coordinate mapping specifying the slice origin and extents in the corresponding matrix. |

Returns `[row, column]` as two `uint32_t` values.

### Constraints

`blockOffset.row()` identifies the EP rank. The expert's token count determines valid rows. The column count is `K`.

### Example

```cpp
// Clip the MatMul input to the expert's actual token count.
auto actualShape = scheduler.RemapActualBlockShape(offset, remapperDst);
```

## Examples and Source Code

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h)
- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README_en.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h)
- [`dispatch_gmm`](../../../../../examples/dispatch_gmm/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm/alltoallv_gmm_v2_device.h)
- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README_en.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README_en.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h)
