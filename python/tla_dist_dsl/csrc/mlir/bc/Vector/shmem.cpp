// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Reuse the pinned upstream TLA device ABI instead of duplicating it here.
#include "dma_common.h"

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
#include "catccos/detail/remote_copy_type.hpp"
#include "shmem.h"
#include "sync_policy.h"

// The mixed helper template selects MIX header implementations without running
// ccec's mixed-kernel transformation on these plain C ABI exports.
// Fail rather than silently compile SHMEM's software core barrier.
#if defined(TLA_DIST_REQUIRE_MIX_SYNC) && !defined(__CCE_AICORE_ENABLE_MIX__)
#error "MIX SHMEM bitcode requires __CCE_AICORE_ENABLE_MIX__ for hardware synchronization"
#endif

template <typename T, bool Get, bool Roce, pipe_t Pipe>
CATLASS_DEVICE void submitTile(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    __ubuf__ uint8_t* scratch, int32_t peer, int32_t qp_idx, int32_t event)
{
    uint64_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint64_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (!rows || !columns)
        return;
    if (srcDesc.stride0 == columns && dstDesc.stride0 == columns) {
        columns *= rows;
        rows = 1;
    }
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    auto source = basePtr(src) + srcOffset;
    auto target = basePtr(dst) + dstOffset;
    // XSCALE/HNS_1825 WQEs encode a 32-bit byte length; UDMA limits a request
    // to 256 MiB. SHMEM's typed API takes elements, including for each chunk.
    constexpr uint64_t maxBytes = Roce ? UINT32_MAX : 256ULL * 1024 * 1024;
    constexpr uint64_t maxElements = maxBytes / sizeof(T);
    for (uint64_t row = 0; row < rows; ++row) {
        auto from = source + row * srcDesc.stride0;
        auto to = target + row * dstDesc.stride0;
        for (uint64_t offset = 0; offset < columns;) {
            uint64_t remaining = columns - offset;
            uint32_t count = static_cast<uint32_t>(remaining < maxElements ? remaining : maxElements);
            auto srcBytes = reinterpret_cast<__gm__ uint8_t*>(from + offset);
            auto dstBytes = reinterpret_cast<__gm__ uint8_t*>(to + offset);
            uint32_t bytes = count * sizeof(T);
            if constexpr (Roce && Get)
                aclshmemx_roce_qp_get_nbi<uint8_t>(dstBytes, srcBytes, scratch, bytes, peer, qp_idx, event);
            else if constexpr (Roce)
                aclshmemx_roce_qp_put_nbi<uint8_t>(dstBytes, srcBytes, scratch, bytes, peer, qp_idx, event);
            else if constexpr (Get)
                aclshmemx_udma_qp_get_nbi<uint8_t, Pipe>(dstBytes, srcBytes, scratch, bytes, peer, qp_idx, event);
            else
                aclshmemx_udma_qp_put_nbi<uint8_t, Pipe>(dstBytes, srcBytes, scratch, bytes, peer, qp_idx, event);
            offset += count;
        }
    }
}

template <typename T, Catccos::detail::CopyDirect Direction, Catccos::detail::CopyTransport Transport>
CATLASS_DEVICE void shmemRemoteCopyGmRowMajorToGmRowMajor(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, memref_t<__ubuf__ T, 1>* ub, const TensorDesc& srcDesc,
    const TensorDesc& dstDesc, const TensorDesc& ubDesc, int32_t peer, int32_t copyEventId)
{
    using ArchTag = Catlass::Arch::Ascend950;
    using Layout = Catlass::layout::RowMajor;
    using RemoteType = Catlass::Gemm::GemmType<T, Layout>;
    using TileRemoteCopy =
        Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, RemoteType, RemoteType, void, Direction, Transport>;

    int64_t ubOffset = ubDesc.coord0 * ubDesc.stride0 + ubDesc.coord1 * ubDesc.stride1;
    uint32_t ubAddress = localAddr(ub) + static_cast<uint32_t>(ubOffset * sizeof(T));
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;

    AscendC::GlobalTensor<T> srcTensor;
    srcTensor.SetGlobalBuffer(basePtr(src) + srcOffset);
    AscendC::GlobalTensor<T> dstTensor;
    dstTensor.SetGlobalBuffer(basePtr(dst) + dstOffset);

    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    Layout srcLayout(rows, columns, srcDesc.stride0);
    Layout dstLayout(rows, columns, dstDesc.stride0);
    AscendC::LocalTensor<T> ubTensor(AscendC::TPosition::VECCALC, ubAddress, elementCount(ub));

    TileRemoteCopy tileRemoteCopy;
    Catlass::MatrixCoord copyShape(rows, columns);

    // The caller supplies one tile and guarantees that ubTensor is large
    // enough. TileRemoteCopy synchronizes MTE2->MTE3 internally. Completion
    // and scratch reuse are explicitly synchronized by the caller.
    tileRemoteCopy(
        dstTensor, dstLayout, srcTensor, srcLayout, copyShape, ubTensor, static_cast<uint32_t>(copyEventId),
        static_cast<uint32_t>(peer));
}

template <typename T>
CATLASS_DEVICE void shmemRemoteGetGmToUb(
    memref_t<__gm__ T, 2>* src, memref_t<__ubuf__ T, 1>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    int32_t peer)
{
    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    AscendC::GlobalTensor<T> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aclshmem_ptr(basePtr(src) + srcOffset, peer)));
    AscendC::LocalTensor<T> local(
        AscendC::TPosition::VECCALC, localAddr(dst) + static_cast<uint32_t>(dstOffset * sizeof(T)), elementCount(dst));
    AscendC::DataCopyExtParams params(
        rows, columns * sizeof(T), (srcDesc.stride0 - columns) * sizeof(T),
        (dstDesc.stride0 - columns) / (32 / sizeof(T)), 0);
    aclshmemi_copy_gm2ub(local, remote, params);
}

template <typename T, bool Compact = false>
CATLASS_DEVICE void shmemRemotePutUbToGm(
    memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    int32_t peer)
{
    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    AscendC::GlobalTensor<T> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aclshmem_ptr(basePtr(dst) + dstOffset, peer)));
    AscendC::LocalTensor<T> local(
        AscendC::TPosition::VECCALC, localAddr(src) + static_cast<uint32_t>(srcOffset * sizeof(T)), elementCount(src));
    AscendC::DataCopyExtParams params(
        rows, columns * sizeof(T), Compact ? 0 : (srcDesc.stride0 - columns) / (32 / sizeof(T)),
        (dstDesc.stride0 - columns) * sizeof(T), 0);
    if constexpr (Compact) {
        // Compact rows consume exactly blockLen bytes from UB, rather than a
        // rounded 32B block. GM stride remains byte-addressed in both modes.
        AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(remote, local, params);
    } else {
        aclshmemi_copy_ub2gm(remote, local, params);
    }
}

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

[aicore] __attribute__((always_inline)) uint64_t shmem_ptr_addr(uint64_t address, int32_t peer)
{
    return reinterpret_cast<uint64_t>(aclshmem_ptr(reinterpret_cast<__gm__ void*>(address), peer));
}

#define REGISTER_SHMEM_REMOTE_COPY(Name, Direction, Transport, DType)                                                \
    [aicore]                                                                                                         \
        __attribute__((always_inline)) void _mlir_ciface_shmem_remote_##Name##_gm_row_major_to_gm_row_major_##DType( \
            memref_t<__gm__ DType, 2>* src, memref_t<__gm__ DType, 2>* dst, memref_t<__ubuf__ DType, 1>* ub,         \
            DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), DESC_ABI_PARAMS(ub), int32_t peer, int32_t copyEventId)      \
    {                                                                                                                \
        shmemRemoteCopyGmRowMajorToGmRowMajor<                                                                       \
            DType, Catccos::detail::CopyDirect::Direction, Catccos::detail::CopyTransport::Transport>(               \
            src, dst, ub, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), TENSOR_DESC_12(ub), peer, copyEventId);          \
    }

REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, float)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, float)
REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, bfloat16_t)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, bfloat16_t)
REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, int32_t)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, int32_t)
REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, uint32_t)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, uint32_t)

#undef REGISTER_SHMEM_REMOTE_COPY

#define REGISTER_NETWORK_COPY(Name, Type, Get, Roce, Pipe)                                                          \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_##Name(                                               \
        memref_t<__gm__ Type, 2>* src, memref_t<__gm__ Type, 2>* dst, memref_t<__ubuf__ uint8_t, 1>* ub,            \
        DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), int32_t peer, int32_t qpIdx, int32_t event)                     \
    {                                                                                                               \
        submitTile<Type, Get, Roce, Pipe>(                                                                          \
            src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), \
            peer, qpIdx, event);                                                                                    \
    }

#define REGISTER_SCALAR_UDMA_COPY(Name, Type, Get)                                                                \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_##Name(                                             \
        memref_t<__gm__ Type, 2>* src, memref_t<__gm__ Type, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), \
        int32_t peer, int32_t qpIdx)                                                                              \
    {                                                                                                             \
        submitTile<Type, Get, false, PIPE_S>(                                                                     \
            src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), nullptr, peer, qpIdx, 0);                         \
    }

#define REGISTER_UDMA_COPIES(Type, Suffix)                                            \
    REGISTER_NETWORK_COPY(shmem_udma_mte3_get##Suffix, Type, true, false, PIPE_MTE3)  \
    REGISTER_NETWORK_COPY(shmem_udma_mte3_put##Suffix, Type, false, false, PIPE_MTE3) \
    REGISTER_SCALAR_UDMA_COPY(shmem_udma_s_get##Suffix, Type, true)                   \
    REGISTER_SCALAR_UDMA_COPY(shmem_udma_s_put##Suffix, Type, false)

REGISTER_UDMA_COPIES(float, )
REGISTER_UDMA_COPIES(bfloat16_t, _bfloat16_t)

#if TLA_DIST_ENABLE_RDMA
#define REGISTER_RDMA_COPIES(Type, Suffix)                                     \
    REGISTER_NETWORK_COPY(shmem_rdma_get##Suffix, Type, true, true, PIPE_MTE3) \
    REGISTER_NETWORK_COPY(shmem_rdma_put##Suffix, Type, false, true, PIPE_MTE3)

REGISTER_RDMA_COPIES(float, )
REGISTER_RDMA_COPIES(bfloat16_t, _bfloat16_t)

#undef REGISTER_RDMA_COPIES
#endif

#undef REGISTER_UDMA_COPIES
#undef REGISTER_SCALAR_UDMA_COPY
#undef REGISTER_NETWORK_COPY

#if TLA_DIST_ENABLE_RDMA
[aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_rdma_quiet(
    int32_t peer, int32_t qp_idx, memref_t<__ubuf__ uint8_t, 1>* ub, int32_t event)
{
    aclshmemx_roce_qp_quiet(peer, qp_idx, reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), event);
}

#endif

[aicore] __attribute__((always_inline)) void shmem_udma_quiet(int32_t peer, int32_t qp_idx)
{
    aclshmemx_udma_qp_quiet(peer, qp_idx);
}

#define REGISTER_SHMEM_DIRECT_COPY(T)                                                                                 \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_remote_get_gm_row_major_to_ub_row_major_##T(      \
        memref_t<__gm__ T, 2>* src, memref_t<__ubuf__ T, 1>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),         \
        int32_t peer)                                                                                                 \
    {                                                                                                                 \
        shmemRemoteGetGmToUb(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), peer);                               \
    }                                                                                                                 \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_##T(      \
        memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),         \
        int32_t peer)                                                                                                 \
    {                                                                                                                 \
        shmemRemotePutUbToGm(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), peer);                               \
    }                                                                                                                 \
    [aicore]                                                                                                          \
        __attribute__((always_inline)) void _mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_##T##_compact( \
            memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),     \
            int32_t peer)                                                                                             \
    {                                                                                                                 \
        shmemRemotePutUbToGm<T, true>(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), peer);                      \
    }

REGISTER_SHMEM_DIRECT_COPY(float)
REGISTER_SHMEM_DIRECT_COPY(bfloat16_t)
REGISTER_SHMEM_DIRECT_COPY(int32_t)
REGISTER_SHMEM_DIRECT_COPY(uint32_t)
#undef REGISTER_SHMEM_DIRECT_COPY

#endif

CATLASS_DEVICE int tlaDistCompare(int cmp)
{
    switch (cmp) {
        case 0:
            return ACLSHMEM_CMP_EQ;
        case 1:
            return ACLSHMEM_CMP_NE;
        case 2:
            return ACLSHMEM_CMP_GT;
        case 3:
            return ACLSHMEM_CMP_GE;
        case 4:
            return ACLSHMEM_CMP_LT;
        case 5:
            return ACLSHMEM_CMP_LE;
        default:
            trap();
            return ACLSHMEM_CMP_EQ;
    }
}
// Bounded private dependency: inspect the pinned state ABI, then call public APIs.
CATLASS_DEVICE __gm__ aclshmem_device_host_state_t* tlaDistCheckedState()
{
    auto* state = aclshmemi_get_state();
    if (state->version != (1U << 16) + sizeof(aclshmem_device_host_state_t)) {
        trap();
        return nullptr;
    }
    if (state->npes <= 0 || state->npes > ACLSHMEM_MAX_PES || state->mype < 0 || state->mype >= state->npes) {
        trap();
        return nullptr;
    }
    return state;
}
using TlaDistRoute = tla_dist_sync::Route;
CATLASS_DEVICE bool tlaDistCheckWorld(__gm__ aclshmem_device_host_state_t* state, TlaDistRoute route)
{
    if (!state)
        return false;
    for (int peer = 0; peer < state->npes; ++peer) {
        if (peer == state->mype)
            continue;
        auto topo = state->topo_list[peer];
        bool reachable = tla_dist_sync::routeAllowed(
            topo & ACLSHMEM_TRANSPORT_MTE, state->p2p_device_heap_base[peer] != nullptr, topo & ACLSHMEM_TRANSPORT_ROCE,
            topo & ACLSHMEM_TRANSPORT_UDMA, route);
        if (!reachable) {
            trap();
            return false;
        }
    }
    return true;
}
CATLASS_DEVICE bool tlaDistResources(__gm__ aclshmem_device_host_state_t* state, bool mte)
{
    uint64_t offset = mte ? state->mte_config.aclshmem_ub : state->rdma_config.aclshmem_ub;
    uint32_t bytes = mte ? state->mte_config.ub_size : state->rdma_config.ub_size;
    uint32_t event = mte ? state->mte_config.sync_id : state->rdma_config.sync_id;
    if (!tla_dist_sync::resourcesAllowed(offset, bytes, event)) {
        trap();
        return false;
    }
    return true;
}
CATLASS_DEVICE void tlaDistCompleteLocal()
{
    AscendC::PipeBarrier<PIPE_ALL>();
    dcci_entire_cache();
}
CATLASS_DEVICE void tlaDistLocalSync()
{
#ifdef __CCE_AICORE_ENABLE_MIX__
    AscendC::SyncAll<true>();
#else
    // RDMA/UDMA callers are promoted to single-side MIX or keep a real MIX.
    // Their local rendezvous cannot fall back to a different engine protocol.
    trap();
#endif
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_sync_all_auto()
{
    auto* state = tlaDistCheckedState();
    if (tlaDistCheckWorld(state, TlaDistRoute::Standard) && tlaDistResources(state, false))
        aclshmem_sync_all();
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_sync_all_mte()
{
    if (tlaDistCheckWorld(tlaDistCheckedState(), TlaDistRoute::Mte))
        aclshmemx_sync_vec_all();
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_barrier_all_auto()
{
    auto* state = tlaDistCheckedState();
    if (!tlaDistCheckWorld(state, TlaDistRoute::Standard) || !tlaDistResources(state, false))
        return;
    tlaDistCompleteLocal();
    aclshmem_barrier_all();
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_barrier_all_mte()
{
    if (!tlaDistCheckWorld(tlaDistCheckedState(), TlaDistRoute::Mte))
        return;
    tlaDistCompleteLocal();
    aclshmemx_sync_vec_all();
}
CATLASS_DEVICE void tlaDistRoce(bool barrier)
{
    auto* state = tlaDistCheckedState();
    if (!tlaDistCheckWorld(state, TlaDistRoute::Roce) || !tlaDistResources(state, false))
        return;
    tlaDistCompleteLocal();
    tlaDistLocalSync();
    if (AscendC::GetBlockIdx() == 0) {
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(state->rdma_config.aclshmem_ub);
        if (barrier)
            aclshmemx_roce_barrier_all(scratch, state->rdma_config.sync_id);
        else
            aclshmemx_roce_sync_all(scratch, state->rdma_config.sync_id);
    }
    tlaDistLocalSync();
    dcci_entire_cache();
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_sync_all_rdma() { tlaDistRoce(false); }
[aicore] __attribute__((always_inline, convergent)) void tla_dist_barrier_all_rdma() { tlaDistRoce(true); }
CATLASS_DEVICE void tlaDistUdma(uint64_t address, bool barrier)
{
    auto* state = tlaDistCheckedState();
    if (!tlaDistCheckWorld(state, TlaDistRoute::Udma))
        return;
    if (!address || address % 64) {
        trap();
        return;
    }
    tlaDistCompleteLocal();
    tlaDistLocalSync();
    if (AscendC::GetBlockIdx() == 0) {
        auto* arena = reinterpret_cast<__gm__ uint64_t*>(address);
        uint64_t epoch = *reinterpret_cast<__gm__ volatile uint64_t*>(arena);
        if (epoch == UINT64_MAX) {
            trap();
            return;
        }
        ++epoch;
        AscendC::GlobalTensor<uint64_t> epochWord;
        epochWord.SetGlobalBuffer(arena);
        epochWord.SetValue(0, epoch);
        AscendC::DataCacheCleanAndInvalid<
            uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(epochWord);
        if (barrier)
            for (int peer = 0; peer < state->npes; ++peer)
                if (peer != state->mype)
                    aclshmemx_udma_quiet(peer);
        unsigned round = 0;
        for (uint32_t distance = 1; distance < static_cast<uint32_t>(state->npes); distance <<= 1, ++round) {
            auto* slot = arena + 8 * (1 + round);
            int peer = (static_cast<uint32_t>(state->mype) + distance) % state->npes;
            aclshmemx_udma_atomic_set<uint64_t>(slot, epoch, peer);
            aclshmem_uint64_wait_until(slot, ACLSHMEM_CMP_GE, epoch);
        }
    }
    tlaDistLocalSync();
    dcci_entire_cache();
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_sync_all_udma(uint64_t state)
{
    tlaDistUdma(state, false);
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_barrier_all_udma(uint64_t state)
{
    tlaDistUdma(state, true);
}
[aicore] __attribute__((always_inline, convergent)) void tla_dist_signal_i32(
    uint64_t addr, int32_t value, int32_t op, int32_t peer)
{
    auto* state = tlaDistCheckedState();
    if (!state || peer < 0 || peer >= state->npes) {
        trap();
        return;
    }
    auto topo = state->topo_list[peer];
    if (!tla_dist_sync::signalAllowed(
            topo & ACLSHMEM_TRANSPORT_MTE, state->p2p_device_heap_base[peer] != nullptr, topo & ACLSHMEM_TRANSPORT_ROCE,
            op == 1, AscendC::GetBlockIdx() == 0) ||
        !tlaDistResources(state, op == 1)) {
        trap();
        return;
    }
    int backend;
    switch (op) {
        case 0:
            backend = ACLSHMEM_SIGNAL_SET;
            break;
        case 1:
            backend = ACLSHMEM_SIGNAL_ADD;
            break;
        default:
            trap();
            return;
    }
    aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t*>(addr), value, backend, peer);
}
// Small-integer thresholds use a 64-bit C ABI, avoiding target-specific
// signext/zeroext attributes. UInt64 never passes through a signed value.
#define TLA_DIST_WAIT(NAME, BACKEND, TYPE, ABI)                                                                     \
    [aicore]                                                                                                        \
        __attribute__((always_inline, convergent)) void tla_dist_wait_##NAME(uint64_t addr, ABI value, int32_t cmp) \
    {                                                                                                               \
        aclshmem_##BACKEND##_wait_until(                                                                            \
            reinterpret_cast<__gm__ TYPE*>(addr), tlaDistCompare(cmp), static_cast<TYPE>(value));                   \
    }
TLA_DIST_WAIT(i8, int8, int8_t, int64_t)
TLA_DIST_WAIT(i16, int16, int16_t, int64_t)
TLA_DIST_WAIT(i32, int32, int32_t, int64_t)
TLA_DIST_WAIT(i64, int64, int64_t, int64_t)
TLA_DIST_WAIT(u8, uint8, uint8_t, uint64_t)
TLA_DIST_WAIT(u16, uint16, uint16_t, uint64_t)
TLA_DIST_WAIT(u32, uint32, uint32_t, uint64_t)
TLA_DIST_WAIT(u64, uint64, uint64_t, uint64_t)
TLA_DIST_WAIT(f32, float, float, float)
#undef TLA_DIST_WAIT
}
