# Communication Dispatch Policies

[简体中文](../../../zh/api/comm/comm_dispatch_policy.md)

> [Source](../../../../include/catccos/comm/comm_dispatch_policy.hpp) · [Block APIs](block/README.md) · [CATCCOS API List](../README.md)

## Overview

Selects the transport, number of UB buffer stages, and shape configuration.

**Operators** AllGather MatMul, QuantMatmul AllToAll, and others · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`AtlasA2CommToShareMem`](#atlasa2commtosharemem) | Selects a shared-to-shared memory copy policy for Atlas A2. |
| [`AtlasA2CommToLocalMem`](#atlasa2commtolocalmem) | Selects a shared-to-local memory copy policy for Atlas A2. |
| [`AtlasCommRemoteCopy`](#atlascommremotecopy) | Configures remote transfers for the specified architecture and number of UB buffer stages. |
| [`AtlasCommUdmaRemoteCopy`](#atlascommudmaremotecopy) | Selects UDMA for remote transfers and sets the number of on-chip buffer stages. |
| [`AtlasCommHierarchicalCopy`](#atlascommhierarchicalcopy) | Selects a hierarchical copy policy that lets the communication block use MTE, UDMA, or RDMA. |
| [`AtlasCommRemoteChunkCopy`](#atlascommremotechunkcopy) | Splits remote data into chunks and configures the UB pipeline for each chunk. |
| [`AtlasCommLocalCopy`](#atlascommlocalcopy) | Configures local copies with static or dynamic partitioning. |
| [`AtlasA2CommLocalCopy`](#atlasa2commlocalcopy) | Selects local copies on Atlas A2 without an explicit architecture argument. |
| [`AtlasA2PerTensorDequant`](#atlasa2pertensordequant) | Configures dequantization on Atlas A2. The [block implementation](block/block_per_tensor_dequant.md) reads the scale vector by column. |
| [`AtlasA2CommRdmaCopy`](#atlasa2commrdmacopy) | Selects the copy policy for RDMA communication blocks on Atlas A2. |
| [`AtlasA5CommLocalCast`](#atlasa5commlocalcast) | Configures local type conversion on Ascend 950. |
| [`EpilogueAscend950DynamicMxQuant`](#epilogueascend950dynamicmxquant) | Sets the group size and rounding mode for dynamic MX quantization on Ascend 950. |

## `AtlasA2CommToShareMem`

**Source** [`comm_dispatch_policy.hpp` L22](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L22) · policy struct · `Catccos::Comm`

### Description

Selects a shared-to-shared memory copy policy for Atlas A2.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA2CommToShareMem {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | Template flag for dynamic or static configuration. The struct defines no separate `IsDynamic` member. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

The destination must lie within the allocated shared memory.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Write local results to shared memory.
using Policy = Catccos::Comm::AtlasA2CommToShareMem<2>;
```

[Back to Index](#api-index)

## `AtlasA2CommToLocalMem`

**Source** [`comm_dispatch_policy.hpp` L29](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L29) · policy struct · `Catccos::Comm`

### Description

Selects a shared-to-local memory copy policy for Atlas A2.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA2CommToLocalMem {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | Template flag for dynamic or static configuration. The struct defines no separate `IsDynamic` member. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

Read each region only after the producer finishes writing it.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Read results from shared memory into local memory.
using Policy = Catccos::Comm::AtlasA2CommToLocalMem<2>;
```

[Back to Index](#api-index)

## `AtlasCommRemoteCopy`

**Source** [`comm_dispatch_policy.hpp` L35](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L35) · policy struct · `Catccos::Comm`

### Description

Configures remote transfers for the specified architecture and number of UB buffer stages.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommRemoteCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `ArchTag_` | `class` | Target architecture type passed to lower-level components as `ArchTag`. |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | Template flag for dynamic or static configuration. The struct defines no separate `IsDynamic` member. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

The tile direction and transport must match the transfer.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

**AllGather MatMul** · Configuring the communication block for A at compile time

The communication policy sets the architecture and number of UB stages. The `TileRemoteCopy` passed to `CommBlock` determines how to write each slice of A to a peer.

```cpp
// Reuse the architecture tag, stage count, and dynamic shape flag from AllGatherMatmulConfig.
using CommDispatchPolicy =
    Catccos::Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;

// Combine the policy, source and destination types, tile copy, and traversal order.
using BlockComm = Catccos::Comm::Block::CommBlock<
    CommDispatchPolicy, RemoteSrcType, RemoteDstType, void, TileRemoteCopy, TileScheduler>;
```

**Source locations** [Communication block configuration L78](../../../../examples/allgather_matmul/allgather_matmul_device.h#L78)

**Related APIs** [`TileRemoteCopy`](../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29), [`CopyDirect`](../../../../include/catccos/detail/remote_copy_type.hpp#L17)

[Back to Index](#api-index)

## `AtlasCommUdmaRemoteCopy`

**Source** [`comm_dispatch_policy.hpp` L41](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L41) · policy struct · `Catccos::Comm`

### Description

Selects UDMA for remote transfers and sets the number of on-chip buffer stages.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <class ArchTag_, uint32_t UB_STAGES_>
struct AtlasCommUdmaRemoteCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `ArchTag_` | `class` | Target architecture type passed to lower-level components as `ArchTag`. |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

The peer must be reachable over an initialized UDMA link.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Configure UDMA transfers within the group.
using Policy = Catccos::Comm::AtlasCommUdmaRemoteCopy<Catlass::Arch::Ascend950, 1>;
```

[Back to Index](#api-index)

## `AtlasCommHierarchicalCopy`

**Source** [`comm_dispatch_policy.hpp` L47](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L47) · policy struct · `Catccos::Comm`

### Description

Selects a hierarchical copy policy that lets the communication block use MTE, UDMA, or RDMA.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommHierarchicalCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `ArchTag_` | `class` | Target architecture type passed to lower-level components as `ArchTag`. |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | Template flag for dynamic or static configuration. The struct defines no separate `IsDynamic` member. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

The group size must match the actual UDMA connectivity domain.

This type supplies the communication block policy. The scheduler selects the destination rank, and the block uses the transport passed to it for this transfer.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

**HierarchicalCommSwizzle · One core per rank**

Consider standalone hierarchical AllToAll on rank 0 with a group size of 2. Each rank has 384 rows to transfer, and `COMM_BLOCK_M = 128`. All transfers span the full width. Read down each column to follow one core across rounds.

Rank 0 uses MTE, rank 1 uses UDMA, and ranks 2 and 3 use RDMA.

The local transfer takes three steps of 128 rows each. Each other rank gets one block spanning all rows in the current window. This block is a scheduling unit. Queue or packet limits may split it further. In QuantMatmul AllToAll, the AIC writes local results directly.

[Transport selection L49](../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L49) · [Block coordinates L104](../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L104)

**QuantMatmul AllToAll** · Configuring hierarchical transfers of MatMul results

The AIC produces the column blocks for each destination. The AIV waits for that destination's data, then sends it through the communication block. Peers in the same group use UDMA and peers in other groups use RDMA. The AIC writes local results directly to the output.

```cpp
// 1 selects a single UB buffer stage. true supplies the block shape at runtime.
using CommDispatch = Catccos::Comm::AtlasCommHierarchicalCopy<ArchTag, 1, true>;
using BlockComm = Catccos::Comm::Block::CommBlock<
    CommDispatch, ByteType, ByteType, void, TileComm, TileSwizzle>;

// Configure the scheduler separately. It selects a transport based on the local and destination groups.
using CommScheduler = Catccos::Comm::Block::HierarchicalCommSwizzle<
    CORE_COUNT, GROUP_SIZE, COMM_BLOCK_M>;
```

**Source locations** [Operator configuration L76](../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h#L76) · [Sending the current window L694](../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L694)

**Related APIs** [`HierarchicalAllToAll`](../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L32), [`CopyTransport`](../../../../include/catccos/detail/remote_copy_type.hpp#L18)

[Back to Index](#api-index)

## `AtlasCommRemoteChunkCopy`

**Source** [`comm_dispatch_policy.hpp` L53](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L53) · policy struct · `Catccos::Comm`

### Description

Splits remote data into chunks and configures the UB pipeline for each chunk.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommRemoteChunkCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `ArchTag_` | `class` | Target architecture type passed to lower-level components as `ArchTag`. |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | Template flag for dynamic or static configuration. The struct defines no separate `IsDynamic` member. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

The split point and both output layouts must match the slice sizes.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Split a communication block during expert dispatch.
using Policy = Catccos::Comm::AtlasCommRemoteChunkCopy<ArchTag, 2, true>;
```

[Back to Index](#api-index)

## `AtlasCommLocalCopy`

**Source** [`comm_dispatch_policy.hpp` L59](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L59) · policy struct · `Catccos::Comm`

### Description

Configures local copies with static or dynamic partitioning.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommLocalCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IsDynamic = IsDynamic_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `ArchTag_` | `class` | Target architecture type passed to lower-level components as `ArchTag`. |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | `true` uses runtime shapes and `false` uses static shapes. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |
| `IsDynamic` | `IsDynamic_` | Indicates whether lower-level components use dynamic configuration. |

### Output A compile-time policy type exposing `ArchTag`, `UB_STAGES`, and `IsDynamic`

### Constraints

The local rank must be able to access both source and destination memory.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Copy blocks between two local regions.
using Policy = Catccos::Comm::AtlasCommLocalCopy<ArchTag, 2>;
```

**Related APIs** [`AtlasA2CommLocalCopy`](#atlasa2commlocalcopy)

[Back to Index](#api-index)

## `AtlasA2CommLocalCopy`

**Source** [`comm_dispatch_policy.hpp` L66](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L66) · type alias · `Catccos::Comm`

### Description

Selects local copies on Atlas A2 without an explicit architecture argument.

Alias template that fixes the architecture argument of `AtlasCommLocalCopy` to `Catlass::Arch::AtlasA2`.

### Declaration

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
using AtlasA2CommLocalCopy =
    AtlasCommLocalCopy<Catlass::Arch::AtlasA2, UB_STAGES_, IsDynamic_>;
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | `true` uses runtime shapes and `false` uses static shapes. |

### Output The type `AtlasCommLocalCopy<Catlass::Arch::AtlasA2, UB_STAGES_, IsDynamic_>`

### Constraints

The architecture is fixed to Atlas A2. Specify the stage count and optional dynamic shape flag.

### Example

```cpp
// Reuse the local copy template on Atlas A2.
using Policy = Catccos::Comm::AtlasA2CommLocalCopy<2>;
```

**Related APIs** [`AtlasCommLocalCopy`](#atlascommlocalcopy)

[Back to Index](#api-index)

## `AtlasA2PerTensorDequant`

**Source** [`comm_dispatch_policy.hpp` L70](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L70) · policy struct · `Catccos::Comm`

### Description

Configures dequantization on Atlas A2. The [block implementation](block/block_per_tensor_dequant.md) reads the scale vector by column.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA2PerTensorDequant {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IsDynamic = IsDynamic_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | `true` uses runtime shapes and `false` uses static shapes. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |
| `IsDynamic` | `IsDynamic_` | Indicates whether lower-level components use dynamic configuration. |

### Output A compile-time policy type exposing `ArchTag`, `UB_STAGES`, and `IsDynamic`

### Constraints

Use with a copy block that reads one scale per column. The scale vector must cover all valid columns.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Configure dequantization of compute results.
using Policy = Catccos::Comm::AtlasA2PerTensorDequant<2>;
```

[Back to Index](#api-index)

## `AtlasA2CommRdmaCopy`

**Source** [`comm_dispatch_policy.hpp` L77](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L77) · policy struct · `Catccos::Comm`

### Description

Selects the copy policy for RDMA communication blocks on Atlas A2.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <uint32_t UB_STAGES_>
struct AtlasA2CommRdmaCopy {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

Initialize RDMA and register the communication region before using the copy block.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Select RDMA writes for a cross-rank gather.
using Policy = Catccos::Comm::AtlasA2CommRdmaCopy<2>;
```

[Back to Index](#api-index)

## `AtlasA5CommLocalCast`

**Source** [`comm_dispatch_policy.hpp` L83](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L83) · policy struct · `Catccos::Comm`

### Description

Configures local type conversion on Ascend 950.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA5CommLocalCast {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `IsDynamic_` | `bool = false` | Template flag for dynamic or static configuration. The struct defines no separate `IsDynamic` member. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |

### Output A compile-time policy type exposing `ArchTag` and `UB_STAGES`

### Constraints

A conversion must be available for the source and destination element types.

`UB_STAGES_` must match the UB allocation of the copy block.

### Example

```cpp
// Convert element types during a local copy.
using Policy = Catccos::Comm::AtlasA5CommLocalCast<2>;
```

[Back to Index](#api-index)

## `EpilogueAscend950DynamicMxQuant`

**Source** [`comm_dispatch_policy.hpp` L89](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L89) · policy struct · `Catccos::Comm`

### Description

Sets the group size and rounding mode for dynamic MX quantization on Ascend 950.

**Inheritance** Policy template. No explicit base class.

### Declaration

```cpp
template <uint32_t UB_STAGES_, uint32_t BLOCK_SIZE_ = 32, int64_t ROUND_MODE_ = 4>
struct EpilogueAscend950DynamicMxQuant {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t BLOCK_SIZE = BLOCK_SIZE_;
    static constexpr int64_t ROUND_MODE = ROUND_MODE_; // 4=rint, 1=floor, 0=round
};
```

### Parameters

**Template Parameters**

| Name | Type | Description and Values |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | Number of alternating UB buffer stages. Memory use depends on the size and number of stages. |
| `BLOCK_SIZE_` | `uint32_t, default 32` | Number of elements in each MX quantization group. |
| `ROUND_MODE_` | `int64_t, default 4` | Rounding mode for quantization. Use 4 for `rint`, 1 for `floor`, or 0 for `round`. |

**Types and Constants**

| Member | Value | Purpose |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | Selects the implementation for the architecture. |
| `UB_STAGES` | `UB_STAGES_` | Sets the number of UB buffer stages. |
| `BLOCK_SIZE` | `BLOCK_SIZE_` | Sets the MX quantization group size. |
| `ROUND_MODE` | `ROUND_MODE_` | Passes the rounding mode. |

### Output A compile-time policy type exposing `ArchTag`, `UB_STAGES`, `BLOCK_SIZE`, and `ROUND_MODE`

### Constraints

The group length and rounding mode must match the quantization implementation and scale layout.

### Example

```cpp
// Generate one MX scale per group of 32 values.
using Policy = Catccos::Comm::EpilogueAscend950DynamicMxQuant<2, 32, 4>;
```

[Back to Index](#api-index)

## Examples and Source Code

- [`allgather_matmul`](../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

See the [operator list](../../operators.md) for more examples.
