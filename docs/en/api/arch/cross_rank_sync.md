# CrossRankSync

[简体中文](../../../zh/api/arch/cross_rank_sync.md)

> [Source](../../../../include/catccos/arch/cross_rank_sync.hpp) · [Component index](README.md) · [CATCCOS API List](../README.md)

## Overview

Coordinate progress between the local rank and its peers using flags.

**Operators** AllGather + MatMul with RDMA writes · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`SetRankFlag`](#setrankflag) | Write a 64-bit flag into a local GM slot. |
| [`SetRemoteRankFlag`](#setremoterankflag) | Send a prepared local flag slot to a peer asynchronously. |
| [`FinalizeRemoteRankFlag`](#finalizeremoterankflag) | Wait for RoCE writes to the specified peer to complete. |
| [`CheckRankFlag`](#checkrankflag) | Wait until the local flag equals the target. |
| [`CheckRemoteRankFlag`](#checkremoterankflag) | Wait until the remote flag equals the target. |
| [`CheckRankOverFlag`](#checkrankoverflag) | Wait until the local flag reaches or exceeds the target. |
| [`CrossRankSync`](#crossranksync) | Publish the local flag to peers and assign cores to wait for each source rank. |
| [`ResetFlags`](#resetflags) | Clear the requested number of flag slots starting at slot 0. |

## `SetRankFlag`

**Source** [`cross_rank_sync.hpp` L35](../../../../include/catccos/arch/cross_rank_sync.hpp#L35) · Device function · `Catccos::Arch`

### Description

Write a 64-bit flag into a local GM slot.

### Declaration

```cpp
void SetRankFlag(__ubuf__ int32_t* ctrlFlagsUB, __gm__ int32_t* buff, int64_t flag);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | Scratch | At least 32 bytes of local UB storage. The function treats it as an array of `int64_t` and uses the first value as the flag. |
| `buff` | `__gm__ int32_t*` | Output | Start of a writable 32-byte local flag slot. |
| `flag` | `int64_t` | Input | Flag value to store in the first `int64_t` of the slot. |

### Output `void`. MTE3 writes 32 bytes back to `buff` with `flag` in the first `int64_t`. The call waits for this write to complete

### Constraints

One copy overwrites four `int64_t` values. Only the first is compared. Leave the other 24 bytes free.

### Example

```cpp
// Record progress in a separate local slot before notifying peers.
Catccos::Arch::SetRankFlag(ctrlFlagsUB, buff, flag);
```

**Related APIs** [`SetRemoteRankFlag`](#setremoterankflag), [`CheckRankFlag`](#checkrankflag)

## `SetRemoteRankFlag`

**Source** [`cross_rank_sync.hpp` L60](../../../../include/catccos/arch/cross_rank_sync.hpp#L60) · Device function · `Catccos::Arch`

### Description

Send a prepared local flag slot to a peer asynchronously.

### Declaration

```cpp
void SetRemoteRankFlag(__gm__ int32_t* buff, int64_t flag, uint32_t peerIdx);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `buff` | `__gm__ int32_t*` | Input | Source slot in local symmetric memory. SHMEM locates the peer slot using this address and `peerIdx`. |
| `flag` | `int64_t` | Reserved | Unused. The transmitted value comes from the first eight bytes of `buff`. |
| `peerIdx` | `uint32_t` | Input | Zero-based global peer rank. RoCE uses QP 0 for this peer. |

### Output `void`. Submits a 32-byte RoCE PUT to the symmetric peer slot at the same offset. The transfer may still be in progress on return

### Constraints

Write `buff` with `SetRankFlag` first. After submitting to multiple peers, call `FinalizeRemoteRankFlag` for each peer before overwriting the source.

### Example

**AllGather + MatMul with RDMA writes** · Notify a peer from the AIV after each transfer round

In `CrossRankSync`, the sending AIV writes progress to each peer. The example shows one peer. The receiver waits for the flag before notifying the AIC.

```cpp
// syncAddr points to this round's symmetric slot. Write the current progress first.
auto* buff = reinterpret_cast<__gm__ int32_t*>(syncAddr);
Catccos::Arch::SetRankFlag(ctrlFlagsUB, buff, flagData);

// Send the slot to the matching peer offset. Passing flagData alone does not populate the slot.
Catccos::Arch::SetRemoteRankFlag(buff, flagData, peerIdx);

// Wait for the peer write. The peer may still need to consume the data.
Catccos::Arch::FinalizeRemoteRankFlag(peerIdx);
```

**Source locations** [Operator synchronization L344](../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L344) · [Flag transmission L178](../../../../include/catccos/arch/cross_rank_sync.hpp#L178)

**Related APIs** [`SetRankFlag`](#setrankflag), [`FinalizeRemoteRankFlag`](#finalizeremoterankflag)

## `FinalizeRemoteRankFlag`

**Source** [`cross_rank_sync.hpp` L76](../../../../include/catccos/arch/cross_rank_sync.hpp#L76) · Device function · `Catccos::Arch`

### Description

Wait for RoCE writes to the specified peer to complete.

### Declaration

```cpp
void FinalizeRemoteRankFlag(uint32_t peerIdx);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `peerIdx` | `uint32_t` | Input | Zero-based global peer rank. RoCE uses QP 0 for this peer. |

### Output `void`. Calls `aclshmemx_roce_quiet` to wait for outstanding operations on the peer's QP 0

### Constraints

Wait separately for every peer sharing the source slot. This does not wait for receivers to read the flag.

### Example

```cpp
// Wait for delivery of this peer's flag before reusing the send slot.
Catccos::Arch::FinalizeRemoteRankFlag(peerIdx);
```

**Related APIs** [`SetRemoteRankFlag`](#setremoterankflag), [`CrossRankSync`](#crossranksync-1)

## `CheckRankFlag`

**Source** [`cross_rank_sync.hpp` L83](../../../../include/catccos/arch/cross_rank_sync.hpp#L83) · Device function · `Catccos::Arch`

### Description

Wait until the local flag equals the target.

### Declaration

```cpp
void CheckRankFlag(
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff,
    int64_t flag);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | Scratch | At least 32 bytes of local UB storage. The function treats it as an array of `int64_t` and uses the first value as the flag. |
| `buff` | `__gm__ int32_t*` | Input | Readable 32-byte local GM slot. Only the first `int64_t` is compared after each UB load. |
| `flag` | `int64_t` | Input | 64-bit value to match exactly. |

### Output `void`. Returns when `v == flag`. Polling has no timeout or error result

### Constraints

For a target of 3, a value of 4 keeps the caller waiting. If the writer has passed 3 and never writes it again, the call blocks indefinitely.

### Example

```cpp
// Wait for the local receive flag to match this round exactly.
Catccos::Arch::CheckRankFlag(ctrlFlagsUB, buff, flag);
```

**Related APIs** [`CheckRankOverFlag`](#checkrankoverflag), [`CheckRemoteRankFlag`](#checkremoterankflag)

## `CheckRemoteRankFlag`

**Source** [`cross_rank_sync.hpp` L106](../../../../include/catccos/arch/cross_rank_sync.hpp#L106) · Device function · `Catccos::Arch`

### Description

Wait until the remote flag equals the target.

### Declaration

```cpp
void CheckRemoteRankFlag(
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff,
    int64_t flag,
    uint32_t peerIdx);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | Scratch | At least 32 bytes of local UB storage. The function treats it as an array of `int64_t` and uses the first value as the flag. |
| `buff` | `__gm__ int32_t*` | In/out | Temporary local symmetric slot. Each GET overwrites it with 32 bytes from the same offset on the peer. |
| `flag` | `int64_t` | Input | 64-bit value to match exactly. |
| `peerIdx` | `uint32_t` | Input | Zero-based global peer rank. RoCE uses QP 0 for this peer. |

### Output `void`. Returns when `v == flag`. Polling has no timeout or error result

### Constraints

Each poll issues a RoCE GET, waits for QP 0, then loads local GM into UB for comparison. Do not use `buff` as another operation's source while polling.

### Example

```cpp
// Use the matching local slot as scratch space to query the peer's progress.
Catccos::Arch::CheckRemoteRankFlag(ctrlFlagsUB, buff, flag, peerIdx);
```

**Related APIs** [`CheckRankFlag`](#checkrankflag)

## `CheckRankOverFlag`

**Source** [`cross_rank_sync.hpp` L139](../../../../include/catccos/arch/cross_rank_sync.hpp#L139) · Device function · `Catccos::Arch`

### Description

Wait until the local flag reaches or exceeds the target.

### Declaration

```cpp
void CheckRankOverFlag(
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff,
    int64_t flag);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | Scratch | At least 32 bytes of local UB storage. The function treats it as an array of `int64_t` and uses the first value as the flag. |
| `buff` | `__gm__ int32_t*` | Input | Readable 32-byte local GM slot. Only the first `int64_t` is compared after each UB load. |
| `flag` | `int64_t` | Input | Minimum progress required to continue. |

### Output `void`. Returns when `v >= flag`. Polling has no timeout or error result

### Constraints

With target 3, a value of 4 returns immediately. Use this check for monotonically increasing counters.

### Example

```cpp
// Wait for local progress to reach the target before consuming the round.
Catccos::Arch::CheckRankOverFlag(ctrlFlagsUB, buff, flag);
```

**Related APIs** [`CheckRankFlag`](#checkrankflag), [`CheckRemoteRankFlag`](#checkremoterankflag)

## `CrossRankSync`

**Source** [`cross_rank_sync.hpp` L163](../../../../include/catccos/arch/cross_rank_sync.hpp#L163) · Device function · `Catccos::Arch`

### Description

Publish the local flag to peers and assign cores to wait for each source rank.

**Execution** Only AIVs with subcore ID 0 participate. The core with `coreIdx == rank` writes the local slot, issues PUTs to all peers and waits for each. Each other participating core with `coreIdx < rankSize` waits for one source.

### Declaration

```cpp
void CrossRankSync(
    int32_t flagIdx,
    int64_t flagData,
    int32_t rank,
    int32_t rankSize,
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `flagIdx` | `int32_t` | Input | Choose `FLAG_ZERO_IDX`, `FLAG_ONE_IDX` or `FLAG_TWO_IDX` (0, 1 or 2). All ranks use the same slot for each synchronization. |
| `flagData` | `int64_t` | Input | 64-bit value to publish and await. All ranks use the same value, distinct from previous flags. |
| `rank` | `int32_t` | Input | Local rank in the range 0 to `rankSize - 1`. |
| `rankSize` | `int32_t` | Input | Number of participating ranks. All ranks use the same size and rank mapping. |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | Scratch | At least 32 bytes of local UB storage. The function treats it as an array of `int64_t` and uses the first value as the flag. |
| `buff` | `__gm__ int32_t*` | In/out | Local symmetric memory base. Reserve `rankSize × 3 × 32` bytes for flags starting 1000 MiB from this base. |

### Output `void`. The sender completes writes to all peers. Each receiving core waits for its source slot to equal `flagData`

### Constraints

The byte offset for source rank `r` is `1000 MiB + (3 × r + flagIdx) × 32`. Launch enough cores to cover all sources. The surrounding `PIPE_ALL` barriers affect only the current core. Synchronize local consumers separately.

### Example

**AllGather + MatMul with RDMA writes** · Notify the AIC after the AIV completes the gather

Synchronize after the round's RDMA writes and before the compute cores read the receive slot. The first local barrier gathers senders before they publish. The second ensures all source flags have arrived before releasing the AIC.

```cpp
// Wait for local AIVs to finish copying before publishing the flag.
Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
Catccos::Arch::CrossRankSync(
    Catccos::Arch::FLAG_ZERO_IDX, commIdx + 1, params.rankIdx, params.rankSize,
    ctrlFlagsUB, reinterpret_cast<__gm__ int32_t*>(params.ptrSymmetric));

// Notify the local AIC only after every source flag has arrived.
Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishCompute[stageId]);
```

**Source locations** [Round synchronization L344](../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L344)

**Related APIs** [`SetRankFlag`](#setrankflag), [`SetRemoteRankFlag`](#setremoterankflag), [`FinalizeRemoteRankFlag`](#finalizeremoterankflag), [`CheckRankFlag`](#checkrankflag)

## `ResetFlags`

**Source** [`cross_rank_sync.hpp` L195](../../../../include/catccos/arch/cross_rank_sync.hpp#L195) · Device function · `Catccos::Arch`

### Description

Clear the requested number of flag slots starting at slot 0.

### Declaration

```cpp
void ResetFlags(
    int32_t numFlags,
    int32_t rank,
    int32_t rankSize,
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `numFlags` | `int32_t` | Input | Number of slots to process, from 0 to 3. A value of 0 skips the loop. |
| `rank` | `int32_t` | Input | Local rank in the range 0 to `rankSize - 1`. |
| `rankSize` | `int32_t` | Input | Number of participating ranks. All ranks use the same size and rank mapping. |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | Scratch | At least 32 bytes of local UB storage. The function treats it as an array of `int64_t` and uses the first value as the flag. |
| `buff` | `__gm__ int32_t*` | In/out | Local symmetric memory base. Reserve `rankSize × 3 × 32` bytes for flags starting 1000 MiB from this base. |

Used by [MX Quantization + AllGather](../comm/kernel/mx_quant_allgather.md) · [Quantization + AllGather](../comm/kernel/quant_allgather.md) · [Quantization + AllToAll](../comm/kernel/quant_alltoall.md) · [AllGather + MatMul with RDMA writes](../dgemm/kernel/allgather_matmul_with_rdma_write.md)

### Output `void`. Calls `CrossRankSync` with flag value 0 for each slot starting at index 0

### Constraints

Complete all previous operations on these slots first. A slot already containing 0 satisfies the wait immediately.

### Example

```cpp
// Reset the slots in the same order on every rank after the previous stage.
Catccos::Arch::ResetFlags(numFlags, rank, rankSize, ctrlFlagsUB, buff);
```

**Related APIs** [`CrossRankSync`](#crossranksync)
