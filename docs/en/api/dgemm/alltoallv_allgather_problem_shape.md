# AllToAllVAllGatherProblemShape

[简体中文](../../../zh/api/dgemm/alltoallv_allgather_problem_shape.md)

> [Source](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp) · [Block APIs](block/README.md) · [CATCCOS API List](../README.md)

## Overview

Query expert ownership, token counts and the local and remote data ranges.

**Operators** AllToAllV Grouped MatMul, Grouped MatMul AllToAllV · **Model** MoE

`MoeConstraints` bounds the parallelism. `AllToAllVAllGatherProblemShape` stores local and global token counts. Match source ranks to local experts before calculating offsets.

**Inheritance** `AllToAllVAllGatherProblemShape` is a runtime shape and `MoeConstraints` a compile-time capacity template. Neither has an explicit base. `DefaultMoeConstraints` aliases `MoeConstraints<2, 8, 8>`.

See the declaration of [`AllToAllVAllGatherProblemShape`](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L33).

## API Index

| API | Description |
| --- | --- |
| [`AllToAllVAllGatherProblemShape`](#alltoallvallgatherproblemshape) | Construct the expert-parallel problem shape and store the current settings. |
| [`AllToAllVAllGatherProblemShape::k`](#alltoallvallgatherproblemshapek) | Return the shared matrix dimension K. |
| [`AllToAllVAllGatherProblemShape::n`](#alltoallvallgatherproblemshapen) | Return the output column count N. |
| [`AllToAllVAllGatherProblemShape::rankSize`](#alltoallvallgatherproblemshaperanksize) | Return the total rank count. |
| [`AllToAllVAllGatherProblemShape::rankIdx`](#alltoallvallgatherproblemshaperankidx) | Return the local rank ID. |
| [`AllToAllVAllGatherProblemShape::epSize`](#alltoallvallgatherproblemshapeepsize) | Return the expert parallel size. |
| [`AllToAllVAllGatherProblemShape::tpSize`](#alltoallvallgatherproblemshapetpsize) | Return the tensor parallel size. |
| [`AllToAllVAllGatherProblemShape::localExpertNum`](#alltoallvallgatherproblemshapelocalexpertnum) | Return the local expert count. |
| [`AllToAllVAllGatherProblemShape::expertNum`](#alltoallvallgatherproblemshapeexpertnum) | Return the global expert count. |
| [`AllToAllVAllGatherProblemShape::localTokensPerExpert`](#alltoallvallgatherproblemshapelocaltokensperexpert) | Get the counts of tokens sent by this rank to experts, as a table or a single entry. |
| [`AllToAllVAllGatherProblemShape::globalTokensPerLocalExpert`](#alltoallvallgatherproblemshapeglobaltokensperlocalexpert) | Get the counts of tokens sent to local experts by each source rank. |

## Template Parameters

### [`MoeConstraints`](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L21)

```cpp
template <uint32_t TP_SIZE_LIMIT_, uint32_t EP_SIZE_LIMIT_, uint32_t LOCAL_EXPERT_NUM_LIMIT_>
struct MoeConstraints;
```

| Parameter | Type and default | Description |
| --- | --- | --- |
| `TP_SIZE_LIMIT_` | `uint32_t` | Limit the tensor parallel size, expert parallel size and local expert count. |
| `EP_SIZE_LIMIT_` | `uint32_t` | Limit the tensor parallel size, expert parallel size and local expert count. |
| `LOCAL_EXPERT_NUM_LIMIT_` | `uint32_t` | Limit the tensor parallel size, expert parallel size and local expert count. |

## API Reference

### `AllToAllVAllGatherProblemShape`

**Source** [`alltoallv_allgather_problem_shape.hpp` L40](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L40)

### Description

Construct the expert-parallel problem shape and store the current settings.

### Declaration

```cpp
CATLASS_HOST_DEVICE AllToAllVAllGatherProblemShape(
    UnderlyingProblemShape const originProblemShape, uint32_t rankSize, uint32_t rankIdx,
    uint32_t epSize, uint32_t expertNum, GM_ADDR ptrLocalTokensPerExpert,
    GM_ADDR ptrGlobalTokensPerLocalExpert);
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `originProblemShape` | `UnderlyingProblemShape const` | Logical problem shape for scheduling. Distributed shapes include a rank dimension. |
| `rankSize` | `uint32_t` | Total number of ranks (`RankSize`). |
| `rankIdx` | `uint32_t` | Zero-based local rank ID in the group. |
| `epSize` | `uint32_t` | Expert parallel size. |
| `expertNum` | `uint32_t` | Total number of experts. |
| `ptrLocalTokensPerExpert` | `GM_ADDR` | Table of local token counts per expert. |
| `ptrGlobalTokensPerLocalExpert` | `GM_ADDR` | Token counts per source rank and local expert. |

### Constraints

`epSize` must be positive and divide both `rankSize` and `expertNum`. Both count tables use `uint32_t`.

### Example

```cpp
// Construct the shape from local token counts and per-source expert counts.
Catccos::DGemm::AllToAllVAllGatherProblemShape problem(
    originProblemShape, rankSize, rankIdx, epSize, expertNum,
    ptrLocalTokensPerExpert, ptrGlobalTokensPerLocalExpert);
```

### `AllToAllVAllGatherProblemShape::k`

**Source** [`alltoallv_allgather_problem_shape.hpp` L53](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L53)

### Description

Return the shared matrix dimension K.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t k() const;
```

### Parameters

No explicit parameters.

### Constraints

Use the K passed to the constructor without further partitioning across ranks.

### Example

```cpp
// Get K for each expert's matrix multiplication.
auto k = problem.k();
```

### `AllToAllVAllGatherProblemShape::n`

**Source** [`alltoallv_allgather_problem_shape.hpp` L56](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L56)

### Description

Return the output column count N.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t n() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns N of the original problem. Clip the last block using its column offset.

### Example

```cpp
// Calculate the output block column count.
auto n = problem.n();
```

### `AllToAllVAllGatherProblemShape::rankSize`

**Source** [`alltoallv_allgather_problem_shape.hpp` L59](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L59)

### Description

Return the total rank count.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t rankSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns the group size including this rank.

### Example

```cpp
// Get the loop bound before iterating over all sources.
auto rankSize = problem.rankSize();
```

### `AllToAllVAllGatherProblemShape::rankIdx`

**Source** [`alltoallv_allgather_problem_shape.hpp` L62](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L62)

### Description

Return the local rank ID.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t rankIdx() const;
```

### Parameters

No explicit parameters.

### Constraints

Set `rankIdx < rankSize` at construction.

### Example

```cpp
// Select this rank's communication shard.
auto rankIdx = problem.rankIdx();
```

### `AllToAllVAllGatherProblemShape::epSize`

**Source** [`alltoallv_allgather_problem_shape.hpp` L65](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L65)

### Description

Return the expert parallel size.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t epSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Specify a nonzero expert parallel size at construction.

### Example

```cpp
// Count tokens sent to each expert parallel group.
auto epSize = problem.epSize();
```

### `AllToAllVAllGatherProblemShape::tpSize`

**Source** [`alltoallv_allgather_problem_shape.hpp` L68](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L68)

### Description

Return the tensor parallel size.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t tpSize() const;
```

### Parameters

No explicit parameters.

### Constraints

Integer division `rankSize / epSize` must be exact.

### Example

```cpp
// Determine how many ranks participate in tensor parallelism per group.
auto tpSize = problem.tpSize();
```

### `AllToAllVAllGatherProblemShape::localExpertNum`

**Source** [`alltoallv_allgather_problem_shape.hpp` L71](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L71)

### Description

Return the local expert count.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t localExpertNum() const;
```

### Parameters

No explicit parameters.

### Constraints

Experts are evenly distributed. `expertNum` must be divisible by `epSize`.

### Example

```cpp
// Iterate over the experts on this rank.
auto localExpertNum = problem.localExpertNum();
```

### `AllToAllVAllGatherProblemShape::expertNum`

**Source** [`alltoallv_allgather_problem_shape.hpp` L74](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L74)

### Description

Return the global expert count.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t expertNum() const;
```

### Parameters

No explicit parameters.

### Constraints

Returns the global expert count. Use `localExpertNum()` when indexing the local expert array.

### Example

```cpp
// Determine the length of the local routing count table.
auto expertNum = problem.expertNum();
```

### `AllToAllVAllGatherProblemShape::localTokensPerExpert`

**Source** [`alltoallv_allgather_problem_shape.hpp` L77](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L77) · [L80](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L80)

### Description

Get the counts of tokens sent by this rank to experts, as a table or a single entry.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t localTokensPerExpert(uint32_t expertIdx) const;
CATLASS_HOST_DEVICE uint32_t localTokensPerExpert(uint32_t epIdx, uint32_t localExpertIdx) const;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `expertIdx` | `uint32_t` | Local or specified expert index. |
| `epIdx` | `uint32_t` | Index within the source expert parallel group. |
| `localExpertIdx` | `uint32_t` | Local or specified expert index. |

### Constraints

Require `epIdx < epSize()` and `localExpertIdx < localExpertNum()`. The 1D overload uses a global expert ID.

### Example

```cpp
// Get the number of tokens this rank sends to an expert.
auto tokens = problem.localTokensPerExpert(epIdx, localExpertIdx);
```

### `AllToAllVAllGatherProblemShape::globalTokensPerLocalExpert`

**Source** [`alltoallv_allgather_problem_shape.hpp` L86](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L86) · [L89](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L89)

### Description

Get the counts of tokens sent to local experts by each source rank.

### Declaration

```cpp
CATLASS_HOST_DEVICE uint32_t globalTokensPerLocalExpert(uint32_t tokenIdx) const;
CATLASS_HOST_DEVICE uint32_t globalTokensPerLocalExpert(
    uint32_t rankIdx, uint32_t localExpertIdx) const;
```

### Parameters

| Parameter | Type and default | Description |
| --- | --- | --- |
| `tokenIdx` | `uint32_t` | Token or source shard index. |
| `rankIdx` | `uint32_t` | Zero-based local rank ID in the group. |
| `localExpertIdx` | `uint32_t` | Local or specified expert index. |

### Constraints

Require `rankIdx < rankSize()` and `localExpertIdx < localExpertNum()`. The linear index is `rankIdx × localExpertNum() + localExpertIdx`.

### Example

```cpp
// Get the token count from a source rank to a local expert.
auto tokens = problem.globalTokensPerLocalExpert(srcRankIdx, localExpertIdx);
```

## Examples and Source Code

- [`alltoallv_grouped_matmul`](../../../../examples/alltoallv_grouped_matmul/README_en.md) · [`alltoallv_grouped_matmul_device.h`](../../../../examples/alltoallv_grouped_matmul/alltoallv_grouped_matmul_device.h)
- [`ascend950_alltoallv_grouped_matmul`](../../../../examples/ascend950_alltoallv_grouped_matmul/README_en.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h)
- [`ascend950_dispatch_ffn_combine`](../../../../examples/ascend950_dispatch_ffn_combine/README_en.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README_en.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h)

For more examples, see the [operator list](../../operators.md).
