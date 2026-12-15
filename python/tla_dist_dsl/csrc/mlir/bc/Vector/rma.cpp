// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// For enabling simt head file in shmem/include/shmem.h
#define USE_SIMT

// Reuse the pinned upstream TLA device ABI instead of duplicating it here.
#include "dma_common.h"

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
#include "catccos/detail/remote_copy_type.hpp"
#include "shmem.h"

enum class UDMAAction { Immediate, Defer, Submit };

template <typename T, bool Get, bool Rdma, UDMAAction Action = UDMAAction::Immediate>
CATLASS_DEVICE void submitTile(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    __ubuf__ uint8_t* scratch, int32_t pe, int32_t qp_idx, int32_t event, aclshmemx_submit_state_t* state = nullptr,
    uint32_t capacity = 0, uint32_t groupBound = 0)
{
    uint64_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint64_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (!rows || !columns) {
        if constexpr (Action == UDMAAction::Submit)
            aclshmemi_kernel_abort("UDMA SUBMIT requires a non-empty tile\n");
        return;
    }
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
    constexpr uint64_t maxBytes = Rdma ? UINT32_MAX : 256ULL * 1024 * 1024;
    constexpr uint64_t maxElements = maxBytes / sizeof(T);
    if constexpr (Action != UDMAAction::Immediate) {
        // Zero selects the checked path. A proven upper bound is constant
        // after inlining. The pinned SHMEM headers supply the actual SQ depth.
        if (!groupBound || groupBound >= shm::UDMA_SQ_BASKBLK_CNT) {
            // Counts include the final request. Check the entire tile before staging
            // its first WQE. Both original extents are uint32_t, so products fit u64.
            uint64_t requests = rows * (1 + (columns - 1) / maxElements);
            uint64_t total = state->pending_count + requests;
            if (total > capacity || total >= shm::UDMA_SQ_BASKBLK_CNT || (reinterpret_cast<uint64_t>(scratch) & 31)) {
                aclshmemi_kernel_abort("UDMA submission exceeds UB/SQ capacity or has unaligned scratch\n");
                return;
            }
        }
    }
    for (uint64_t row = 0; row < rows; ++row) {
        auto from = source + row * srcDesc.stride0;
        auto to = target + row * dstDesc.stride0;
        for (uint64_t offset = 0; offset < columns;) {
            uint64_t remaining = columns - offset;
            uint32_t count = static_cast<uint32_t>(remaining < maxElements ? remaining : maxElements);
            auto srcBytes = reinterpret_cast<__gm__ uint8_t*>(from + offset);
            auto dstBytes = reinterpret_cast<__gm__ uint8_t*>(to + offset);
            uint32_t bytes = count * sizeof(T);
            if constexpr (Action != UDMAAction::Immediate) {
                if (Action == UDMAAction::Submit && row + 1 == rows && count == remaining) {
                    if constexpr (Get)
                        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>(
                            dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event, aclshmemx_submit_t{*state});
                    else
                        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SUBMIT_DEFAULT>(
                            dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event, aclshmemx_submit_t{*state});
                } else {
                    if constexpr (Get)
                        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>(
                            dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event, aclshmemx_defer_t{*state});
                    else
                        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>(
                            dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event, aclshmemx_defer_t{*state});
                }
            } else if constexpr (Rdma && Get)
                aclshmemx_roce_qp_get_nbi<uint8_t>(dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event);
            else if constexpr (Rdma)
                aclshmemx_roce_qp_put_nbi<uint8_t>(dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event);
            else if constexpr (Get)
                aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_MTE3>(dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event);
            else
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(dstBytes, srcBytes, scratch, bytes, pe, qp_idx, event);
            offset += count;
        }
    }
}

template <typename T, Catccos::detail::CopyDirect Direction, Catccos::detail::CopyTransport Transport>
CATLASS_DEVICE void shmemRemoteCopyGmRowMajorToGmRowMajor(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, memref_t<__ubuf__ T, 1>* ub, const TensorDesc& srcDesc,
    const TensorDesc& dstDesc, const TensorDesc& ubDesc, int32_t pe, int32_t copyEventId)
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
        static_cast<uint32_t>(pe));
}

template <typename T>
CATLASS_DEVICE void shmemRemoteGetGmToUb(
    memref_t<__gm__ T, 2>* src, memref_t<__ubuf__ T, 1>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    int32_t pe)
{
    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    AscendC::GlobalTensor<T> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aclshmem_ptr(basePtr(src) + srcOffset, pe)));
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
    int32_t pe)
{
    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    AscendC::GlobalTensor<T> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aclshmem_ptr(basePtr(dst) + dstOffset, pe)));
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

// Preserve the full FP64 payload without requiring device floating-point arithmetic.
using float64_bits_t = uint64_t;

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

static_assert(sizeof(aclshmemx_submit_state_t) == 8 && alignof(aclshmemx_submit_state_t) == 4);
static_assert(ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE == 64);

[aicore] __attribute__((always_inline)) void shmem_udma_init(aclshmemx_submit_state_t* state)
{
    *state = aclshmemx_submit_state_t{};
}

[aicore] __attribute__((always_inline)) void shmem_udma_require_submitted(aclshmemx_submit_state_t* state)
{
    if (state->pending_count)
        aclshmemi_kernel_abort("UDMA DEFER reached quiet or scope exit without SUBMIT\n");
}

[aicore] __attribute__((always_inline)) void shmem_udma_validate_alignment(int64_t address)
{
    if (address & 31)
        aclshmemi_kernel_abort("UDMA requires 32-byte aligned scratch\n");
}

[aicore] __attribute__((always_inline)) void shmem_udma_validate_queue(int64_t pe, int64_t qp)
{
    auto* device = aclshmemi_get_state();
    auto* info = aclshmemi_udma_qp_info_fetch();
    if (!device || !info) {
        aclshmemi_kernel_abort("UDMA requires initialized resources\n");
        return;
    }
    // Combine independent metadata checks without serializing the loads.
    // Validate both indices before narrowing or accessing any queue table.
    const int invalidPe = static_cast<int>(!device->is_aclshmem_initialized) | !device->heap_base | (pe < 0) |
                          (pe >= device->npes) | (pe == device->mype);
    const int invalidQp = static_cast<int>(!info->direct.sq_ptr) | !info->direct.scq_ptr | !info->direct.mem_ptr |
                          (static_cast<uint64_t>(qp) >= info->qp_num);
    if (invalidPe | invalidQp)
        aclshmemi_kernel_abort("UDMA requires a valid remote PE and direct QP\n");
}

[aicore] __attribute__((always_inline)) void shmem_udma_check_distinct(
    aclshmemx_submit_state_t* other, int64_t pe, int64_t qp, int64_t otherPe, int64_t otherQp)
{
    if (other->pending_count && pe == otherPe && qp == otherQp)
        aclshmemi_kernel_abort("UDMA queue already has deferred requests\n");
}

#define REGISTER_SHMEM_REMOTE_COPY(Name, Direction, Transport, DType)                                                \
    [aicore]                                                                                                         \
        __attribute__((always_inline)) void _mlir_ciface_shmem_remote_##Name##_gm_row_major_to_gm_row_major_##DType( \
            memref_t<__gm__ DType, 2>* src, memref_t<__gm__ DType, 2>* dst, memref_t<__ubuf__ DType, 1>* ub,         \
            DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), DESC_ABI_PARAMS(ub), int32_t pe, int32_t copyEventId)        \
    {                                                                                                                \
        shmemRemoteCopyGmRowMajorToGmRowMajor<                                                                       \
            DType, Catccos::detail::CopyDirect::Direction, Catccos::detail::CopyTransport::Transport>(               \
            src, dst, ub, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), TENSOR_DESC_12(ub), pe, copyEventId);            \
    }

#define REGISTER_NETWORK_COPY(Name, Type, Get, Rdma)                                                                \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_##Name(                                               \
        memref_t<__gm__ Type, 2>* src, memref_t<__gm__ Type, 2>* dst, memref_t<__ubuf__ uint8_t, 1>* ub,            \
        DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), int32_t pe, int32_t qpIdx, int32_t event)                       \
    {                                                                                                               \
        submitTile<Type, Get, Rdma>(                                                                                \
            src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), \
            pe, qpIdx, event);                                                                                      \
    }

#define REGISTER_UDMA_ACTION(Name, Type, Get, Action)                                                               \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_##Name(                                               \
        memref_t<__gm__ Type, 2>* src, memref_t<__gm__ Type, 2>* dst, memref_t<__ubuf__ uint8_t, 1>* ub,            \
        DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), int32_t pe, int32_t qpIdx, int32_t event, uint32_t groupBound,  \
        aclshmemx_submit_state_t* state)                                                                            \
    {                                                                                                               \
        submitTile<Type, Get, false, UDMAAction::Action>(                                                           \
            src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), \
            pe, qpIdx, event, state, elementCount(ub) / ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE, groupBound);             \
    }

#if TLA_DIST_ENABLE_RDMA
#define REGISTER_RDMA_COPIES(Type, Suffix)                          \
    REGISTER_NETWORK_COPY(shmem_rdma_get##Suffix, Type, true, true) \
    REGISTER_NETWORK_COPY(shmem_rdma_put##Suffix, Type, false, true)
#else
#define REGISTER_RDMA_COPIES(Type, Suffix)
#endif

#define REGISTER_SHMEM_DIRECT_COPY(T)                                                                                 \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_remote_get_gm_row_major_to_ub_row_major_##T(      \
        memref_t<__gm__ T, 2>* src, memref_t<__ubuf__ T, 1>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),         \
        int32_t pe)                                                                                                   \
    {                                                                                                                 \
        shmemRemoteGetGmToUb(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), pe);                                 \
    }                                                                                                                 \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_##T(      \
        memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),         \
        int32_t pe)                                                                                                   \
    {                                                                                                                 \
        shmemRemotePutUbToGm(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), pe);                                 \
    }                                                                                                                 \
    [aicore]                                                                                                          \
        __attribute__((always_inline)) void _mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_##T##_compact( \
            memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),     \
            int32_t pe)                                                                                               \
    {                                                                                                                 \
        shmemRemotePutUbToGm<T, true>(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), pe);                        \
    }

#define RMA_TYPE(mlirName, T, suffix)                                     \
    REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, T)                          \
    REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, T)                          \
    REGISTER_SHMEM_DIRECT_COPY(T)                                         \
    REGISTER_NETWORK_COPY(shmem_udma_get##suffix, T, true, false)         \
    REGISTER_NETWORK_COPY(shmem_udma_put##suffix, T, false, false)        \
    REGISTER_UDMA_ACTION(shmem_udma_get_defer##suffix, T, true, Defer)    \
    REGISTER_UDMA_ACTION(shmem_udma_get_submit##suffix, T, true, Submit)  \
    REGISTER_UDMA_ACTION(shmem_udma_put_defer##suffix, T, false, Defer)   \
    REGISTER_UDMA_ACTION(shmem_udma_put_submit##suffix, T, false, Submit) \
    REGISTER_RDMA_COPIES(T, suffix)
#include "RemoteCopyTypes.inc"
#undef RMA_TYPE
#undef REGISTER_SHMEM_REMOTE_COPY
#undef REGISTER_NETWORK_COPY
#undef REGISTER_UDMA_ACTION
#undef REGISTER_RDMA_COPIES
#undef REGISTER_SHMEM_DIRECT_COPY

#endif

// The public blocking wrappers use the transport and scratch configured in SHMEM state.
#define DEFINE_SCALAR(NAME, TYPE)                                                                    \
    [aicore] __attribute__((always_inline)) void dist_p_##NAME(uint64_t dst, TYPE value, int32_t pe) \
    {                                                                                                \
        aclshmem_##NAME##_p(reinterpret_cast<__gm__ TYPE*>(dst), value, pe);                         \
    }                                                                                                \
    [aicore] __attribute__((always_inline)) TYPE dist_g_##NAME(uint64_t src, int32_t pe)             \
    {                                                                                                \
        return aclshmem_##NAME##_g(reinterpret_cast<__gm__ TYPE*>(src), pe);                         \
    }
#define DEFINE_COPY(OP, NAME, TYPE)                                                                                  \
    [aicore] __attribute__((always_inline)) void dist_##OP##_gm_##NAME(                                              \
        uint64_t dst, uint64_t src, uint32_t count, int32_t pe)                                                      \
    {                                                                                                                \
        aclshmem_##NAME##_##OP(reinterpret_cast<__gm__ TYPE*>(dst), reinterpret_cast<__gm__ TYPE*>(src), count, pe); \
    }
#define DEFINE_TYPE(NAME, TYPE) DEFINE_SCALAR(NAME, TYPE) DEFINE_COPY(put, NAME, TYPE) DEFINE_COPY(get, NAME, TYPE)
DEFINE_TYPE(int8, int8_t)
DEFINE_TYPE(int16, int16_t)
DEFINE_TYPE(int32, int32_t)
DEFINE_TYPE(int64, int64_t)
DEFINE_TYPE(half, half)
DEFINE_TYPE(float, float)
DEFINE_TYPE(bfloat16, bfloat16_t)

#undef DEFINE_TYPE
#undef DEFINE_COPY
#undef DEFINE_SCALAR

// SIMT scalar, thread, warp and block operations.
#define SIMT_FN __simt_callee__ __attribute__((always_inline))
SIMT_FN uint64_t dist_simt_ptr(uint64_t addr, int32_t pe)
{
    return reinterpret_cast<uint64_t>(simt::aclshmem_ptr(reinterpret_cast<__gm__ void*>(addr), pe));
}
#define DEFINE_SCALAR(NAME, TYPE)                                                  \
    SIMT_FN void dist_simt_p_##NAME(uint64_t dst, TYPE value, int32_t pe)          \
    {                                                                              \
        simt::aclshmem_##NAME##_p(reinterpret_cast<__gm__ TYPE*>(dst), value, pe); \
    }                                                                              \
    SIMT_FN TYPE dist_simt_g_##NAME(uint64_t src, int32_t pe)                      \
    {                                                                              \
        return simt::aclshmem_##NAME##_g(reinterpret_cast<__gm__ TYPE*>(src), pe); \
    }

#define COPY(NAME, TYPE, OP, SPACE, DST, SRC, FUNC)                                                    \
    SIMT_FN void dist_simt_##OP##_##SPACE##_##NAME(uint64_t dst, uint64_t src, uint32_t n, int32_t pe) \
    {                                                                                                  \
        simt::FUNC(reinterpret_cast<DST TYPE*>(dst), reinterpret_cast<SRC TYPE*>(src), n, pe);         \
    }
#define PUT(NAME, TYPE, OP, FUNC) \
    COPY(NAME, TYPE, OP, gm, __gm__, __gm__, FUNC) COPY(NAME, TYPE, OP, ub, __gm__, __ubuf__, FUNC)
#define GET(NAME, TYPE, OP, FUNC) \
    COPY(NAME, TYPE, OP, gm, __gm__, __gm__, FUNC) COPY(NAME, TYPE, OP, ub, __ubuf__, __gm__, FUNC)
#define GROUP(NAME, TYPE, SCOPE)                                         \
    PUT(NAME, TYPE, put_##SCOPE, aclshmemx_##NAME##_put_##SCOPE)         \
    GET(NAME, TYPE, get_##SCOPE, aclshmemx_##NAME##_get_##SCOPE)         \
    PUT(NAME, TYPE, put_nbi_##SCOPE, aclshmemx_##NAME##_put_nbi_##SCOPE) \
    GET(NAME, TYPE, get_nbi_##SCOPE, aclshmemx_##NAME##_get_nbi_##SCOPE)
#define DEFINE_TYPE(NAME, TYPE)                         \
    DEFINE_SCALAR(NAME, TYPE)                           \
    PUT(NAME, TYPE, put, aclshmem_##NAME##_put)         \
    GET(NAME, TYPE, get, aclshmem_##NAME##_get)         \
    PUT(NAME, TYPE, put_nbi, aclshmem_##NAME##_put_nbi) \
    GET(NAME, TYPE, get_nbi, aclshmem_##NAME##_get_nbi) GROUP(NAME, TYPE, block) GROUP(NAME, TYPE, warp)

// qp_num is configured by the host and can only be checked on the device.
// SHMEM's own range check is conditional on its debug build.
static SIMT_FN void check_udma_queue(uint32_t qp)
{
    auto info = simt::aclshmemi_simt_udma_info_fetch();
    if (!info || qp >= info->qp_num) {
        __trap();
    }
}

// UDMA validates the byte length and takes a queue index; the byte ABI avoids duplicating WQE logic per dtype.
#define UDMA(OP, SCOPE)                                                                                     \
    SIMT_FN void dist_simt_udma_##OP##_nbi_##SCOPE(                                                         \
        uint64_t dst, uint64_t src, uint32_t bytes, int32_t pe, uint32_t qp)                                \
    {                                                                                                       \
        check_udma_queue(qp);                                                                               \
        simt::aclshmemx_udma_qp_##OP##_nbi_##SCOPE<uint8_t>(                                                \
            reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src), bytes, pe, qp); \
    }
#define QUIET(SCOPE)                                              \
    SIMT_FN void dist_simt_quiet_##SCOPE(int32_t pe, uint32_t qp) \
    {                                                             \
        check_udma_queue(qp);                                     \
        simt::aclshmemx_udma_qp_quiet_##SCOPE(pe, qp);            \
    }
UDMA(put, warp)
UDMA(get, warp)
UDMA(put, block)
UDMA(get, block)
QUIET(warp)
QUIET(block)
DEFINE_TYPE(int8, int8_t)
DEFINE_TYPE(int16, int16_t)
DEFINE_TYPE(int32, int32_t)
DEFINE_TYPE(int64, int64_t)
DEFINE_TYPE(half, half)
DEFINE_TYPE(float, float)
DEFINE_TYPE(bfloat16, bfloat16_t)

#undef QUIET
#undef UDMA
#undef DEFINE_TYPE
#undef GROUP
#undef GET
#undef PUT
#undef COPY
#undef DEFINE_SCALAR
#undef SIMT_FN
}
