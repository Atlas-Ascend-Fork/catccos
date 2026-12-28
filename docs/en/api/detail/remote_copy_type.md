# CopyDirect / CopyTransport

[简体中文](../../../zh/api/detail/remote_copy_type.md)

> [Source](../../../../include/catccos/detail/remote_copy_type.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

Combine direction and transport to select a copy implementation.

**Operators** All cross-rank copies · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`CopyDirect`](#copydirect) | Specify which rank holds the source and which holds the destination. |
| [`CopyTransport`](#copytransport) | Select the transport for copying data. |

## `CopyDirect`

**Source** [`remote_copy_type.hpp` L17](../../../../include/catccos/detail/remote_copy_type.hpp#L17) · `Catccos::detail`

### Description

Specify which rank holds the source and which holds the destination.

### Declaration

```cpp
enum class CopyDirect { Put, Get };
```

### Parameters

**Enum value**

| Name | Direction | Meaning |
| --- | --- | --- |
| `Put` | Local GM → peer GM | Write local data to the peer. |
| `Get` | Peer GM → local GM | Read data from the peer. |

### Output Select the direction of TileRemoteCopy. The enum alone starts no transfer

### Constraints

Use `Put` to write and `Get` to read. The selected tile specialization must support that direction.

### Example

**MatMul ReduceScatter** · An AIV reads shards from other ranks for reduction

Each peer places this rank's matrix product in symmetric memory. The local rank reads the products with Get and writes them to its output using atomic addition.

```cpp
// Choose Get because the intermediate result is remote and the output is local.
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
// Get selects the direction. The enclosing AIV code enables accumulation with SetAtomicAdd.
```

**Source locations** [Select Get at L68](../../../../examples/matmul_reduce_scatter/matmul_reduce_scatter_device.h#L68) · [Reduction loop at L302](../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L302)

**Related APIs** [`CopyTransport`](#copytransport), [`TileRemoteCopy`](../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29)

## `CopyTransport`

**Source** [`remote_copy_type.hpp` L18](../../../../include/catccos/detail/remote_copy_type.hpp#L18) · `Catccos::detail`

### Description

Select the transport for copying data.

### Declaration

```cpp
enum class CopyTransport { Mte, Rdma, Udma };
```

### Parameters

**Enum value**

| Name | Transport | Meaning |
| --- | --- | --- |
| `Mte` | `MTE` | Copy 2D data through UB. Resolve the remote address with aclshmem_ptr. |
| `Rdma` | `RDMA` | Submit a RoCE transfer on QP 0 and wait for completion inside the tile. |
| `Udma` | `UDMA` | Submit a nonblocking request. The caller must wait before consuming results, signaling completion or reusing GM. |

### Output Select the TileRemoteCopy implementation. The enum alone starts no transfer

### Constraints

The transport must match the initialized backend, target device and tile specialization.

### Example

**AllGather MatMul (UDMA)** · Select separate transports for local copies and remote writes

Both paths use Put. Selecting different CopyTransport values at compile time produces separate MTE and UDMA copy objects.

```cpp
// Use MTE for the local copy.
using TileLocalCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    CopyDirect::Put, CopyTransport::Mte>;

// The local rank initiates remote writes through UDMA.
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    CopyDirect::Put, CopyTransport::Udma>;
```

**Source locations** [Tile settings at L65](../../../../examples/ascend950_allgather_matmul_udma/ascend950_allgather_matmul_udma_device.h#L65) · [Execution paths at L276](../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp#L276)

**Related APIs** [`CopyDirect`](#copydirect), [`TileRemoteCopy`](../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29)

## Examples and Source Code

- [`allgather_matmul`](../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README_en.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

For more examples, see the [operator list](../../operators.md).
