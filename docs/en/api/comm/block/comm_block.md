# CommBlock

[简体中文](../../../../zh/api/comm/block/comm_block.md)

> [Source](../../../../../include/catccos/comm/block/comm_block.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Source

[`comm_block.hpp` L19](../../../../../include/catccos/comm/block/comm_block.hpp#L19) · `Catccos::Comm::Block`

## Description

A generic block template that selects the copy implementation for a communication policy.

**Operators** AllGather MatMul, QuantMatmul AllToAll, and others · **Model** General

Choose a [communication policy](../comm_dispatch_policy.md), then pass the tensor and block types required by the specialization.

**Inheritance** `CommBlock` is a class template. Its first parameter selects the communication policy. `Args...` supplies the source and destination types and other specialization parameters. No explicit base class.

## Signature

```cpp
template <class DispatchPolicy, class... Args>
class CommBlock;
```

## Parameters

### Template Parameters

[`CommBlock`](../../../../../include/catccos/comm/block/comm_block.hpp#L19)

| Parameter | Type and Default | Description |
| --- | --- | --- |
| `DispatchPolicy` | `class` | Policy type selecting the architecture, pipeline depth, and specialization. |
| `Args` | `class...` | Tensor and tile types required by the specialization, in declaration order. |

## Constraints

`DispatchPolicy` and the remaining type arguments must match a [copy specialization](comm_block_remote_copy.md). Otherwise, the primary template rejects the instantiation at compile time.

## Example

```cpp
// Select a cross-rank copy block for matrix A in AllGather MatMul.
using CommDispatchPolicy = Catccos::Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;
using BlockComm = Catccos::Comm::Block::CommBlock<
    CommDispatchPolicy, RemoteSrcType, RemoteDstType, void, TileRemoteCopy, TileScheduler>;
```

## Examples and Source Code

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

See the [operator list](../../../operators.md) for more examples.

Direct dependencies · [Shared-to-local copy](comm_block_to_local_mem.md) · [Copy to shared memory](comm_block_to_share_mem.md) · [Remote block copy](comm_block_remote_copy.md) · [Hierarchical block copy](comm_block_hierarchical_copy.md) · [Remote data splitting](comm_block_remote_chunk_copy.md) · [Local block copy](comm_block_local_copy.md) · [RDMA block copy](comm_block_rdma_copy.md)
