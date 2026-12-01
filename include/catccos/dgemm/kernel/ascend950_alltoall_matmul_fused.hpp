/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CATCCOS_DGEMM_KERNEL_ASCEND950_ALLTOALL_MATMUL_FUSED_HPP
#define CATCCOS_DGEMM_KERNEL_ASCEND950_ALLTOALL_MATMUL_FUSED_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "catccos/catccos.hpp"
#include "catccos/comm/kernel/ascend950_hierarchical_barrier.hpp"
#include "catccos/comm/tile/tile_hierarchical_ready.hpp"
#include "catccos/detail/remote_copy_type.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"
#include "shmem.h"

namespace Catccos::DGemm::Kernel::AllToAllMatmul {

constexpr uint32_t MAX_RANKS = 32;
constexpr uint32_t MAX_LOCAL_DEVICES = 16;
constexpr uint32_t DEFAULT_RING_SLOTS = 4;
constexpr uint32_t SelectTileK(uint32_t localK) { return localK % 256 == 0 ? 256 : (localK % 128 == 0 ? 128 : 64); }

constexpr uint32_t Gcd(uint32_t a, uint32_t b)
{
    while (b != 0) {
        const uint32_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}
using Ready = Comm::Tile::TileHierarchicalReady;
constexpr uint64_t ALIGNMENT = 512;
constexpr uint32_t MAX_AIC_COUNT = 128;
constexpr uint64_t MIB = 1024ULL * 1024;
constexpr uint64_t HEAP_GRANULARITY = 2 * MIB;

CATLASS_HOST_DEVICE constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

struct TailSchedule {
    uint32_t rowTile = 0;
    uint32_t extraRowTiles = 0;
    uint32_t firstCore = 0;
    uint32_t activeCores = 0;
    uint32_t tileRows = 0;

    CATLASS_HOST_DEVICE static TailSchedule Make(
        uint32_t m, uint32_t n, uint32_t window, uint32_t tileM, uint32_t tileN, uint32_t cores)
    {
        const uint32_t fullWindows = (m - 1) / window;
        const uint32_t rows = m - fullWindows * window;
        const uint32_t tileRows = (rows - 1) / tileM + 1;
        const uint32_t tileCols = (n - 1) / tileN + 1;
        const uint64_t previousTiles = uint64_t(fullWindows) * (window / tileM) * tileCols;
        const uint32_t firstCore = previousTiles % cores;
        TailSchedule schedule{tileM, 0, firstCore, cores, tileRows};
        // Partial N tiles have different costs; retain their original mapping.
        if (n % tileN != 0) {
            return schedule;
        }
        const uint32_t rowUnits = (rows + 15) / 16;
        const uint32_t lightCores = cores - firstCore;
        const uint64_t maxCalls = (firstCore + uint64_t(tileRows) * tileCols + cores - 1) / cores;
        // Consider the existing block count; extra splits must not lengthen the matmul sequence.
        const uint32_t maxSplits = ::Max(
            uint64_t(tileRows),
            ::Min(uint64_t(rowUnits), ::Min(maxCalls * lightCores, uint64_t(UINT32_MAX)) / tileCols));
        uint64_t bestWork = UINT64_MAX;
        // Score every feasible split and the normal tiling by the same cumulative-work rule.
        // Evaluate normal tiling first so equal scores retain its mapping.
        for (uint32_t splits = tileRows; splits <= maxSplits + 1; ++splits) {
            TailSchedule candidate{tileM, 0, firstCore, cores, tileRows};
            if (splits > tileRows) {
                const uint32_t parts = splits - 1;
                // Remapping the existing blocks must also respect the per-core call limit.
                if (uint64_t(parts) * tileCols > maxCalls * lightCores) {
                    continue;
                }
                candidate = {rowUnits / parts * 16, rowUnits % parts, firstCore, lightCores, parts};
            }
            uint64_t peakWork = 0;
            for (uint32_t core = 0; core < cores; ++core) {
                // The full tiles common to all cores do not affect the comparison.
                uint64_t work = core < firstCore ? tileM : 0;
                const uint32_t offset = (core + cores - firstCore) % cores;
                for (uint64_t tile = offset;
                     offset < candidate.activeCores && tile < uint64_t(candidate.tileRows) * tileCols;
                     tile += candidate.activeCores) {
                    const uint32_t part = tile % candidate.tileRows;
                    const uint32_t row = (tile / candidate.tileRows) % 2 == 0 ? part : candidate.tileRows - 1 - part;
                    const uint32_t begin = row * candidate.rowTile + ::Min(row, candidate.extraRowTiles) * 16;
                    work +=
                        AlignUp(::Min(rows - begin, candidate.rowTile + (row < candidate.extraRowTiles ? 16 : 0)), 16);
                }
                peakWork = ::Max(peakWork, work);
            }
            if (peakWork < bestWork) {
                bestWork = peakWork;
                schedule = candidate;
            }
        }
        return schedule;
    }
};

class RingControl {
public:
    static constexpr uint32_t SLOT_WORDS = Ready::SLOT_WORDS;
    static constexpr uint64_t Bytes(uint32_t ranks) { return (3 * ranks + 2 + MAX_AIC_COUNT) * Ready::SLOT_BYTES; }

    CATLASS_DEVICE RingControl(GM_ADDR alignedWorkspace, uint32_t ranks)
        : words(reinterpret_cast<__gm__ uint32_t*>(alignedWorkspace)), ranks(ranks)
    {}

    CATLASS_DEVICE static uint32_t Load(__gm__ uint32_t* ptr)
    {
        FlushLine(ptr);
        return *reinterpret_cast<__gm__ volatile uint32_t*>(ptr);
    }

    CATLASS_DEVICE static void Store(__gm__ uint32_t* ptr, uint32_t ticket)
    {
        *reinterpret_cast<__gm__ volatile uint32_t*>(ptr) = ticket;
        FlushLine(ptr);
    }

    CATLASS_DEVICE uint32_t ReadFrontier() const { return Load(Line(2 * ranks)); }

    CATLASS_DEVICE bool TryPublishFrontier(uint32_t selfRank, uint32_t ticket) const
    {
        for (uint32_t source = 0; source < ranks; ++source) {
            if (source != selfRank && Load(Line(source)) < ticket) {
                return false;
            }
        }
        Store(Line(2 * ranks), ticket);
        return true;
    }

    CATLASS_DEVICE void WaitReady(uint32_t ticket) const
    {
        aclshmem_uint32_wait_until(Line(2 * ranks), ACLSHMEM_CMP_GE, ticket);
    }

    CATLASS_DEVICE __gm__ uint32_t* FreePtr() const { return Line(2 * ranks + 1); }
    CATLASS_DEVICE uint32_t ReadFree() const { return Load(FreePtr()); }
    CATLASS_DEVICE void PublishDone(uint32_t aic, uint32_t ticket) const { Store(Line(2 * ranks + 2 + aic), ticket); }
    CATLASS_DEVICE __gm__ uint32_t* CreditPtr(uint32_t peer) const
    {
        return Line(2 * ranks + 2 + MAX_AIC_COUNT + peer);
    }

    CATLASS_DEVICE void ReleaseConsumed(uint32_t frontier, uint32_t& releasedTicket) const
    {
        uint32_t consumed = frontier;
        const uint32_t coreCount = AscendC::GetBlockNum();
        for (uint32_t aic = 0; aic < coreCount && consumed > releasedTicket; ++aic) {
            consumed = ::Min(consumed, Load(Line(2 * ranks + 2 + aic)));
        }
        if (consumed > releasedTicket) {
            Store(FreePtr(), consumed);
            releasedTicket = consumed;
        }
    }

private:
    CATLASS_DEVICE __gm__ uint32_t* Line(uint32_t index) const { return words + index * SLOT_WORDS; }

    CATLASS_DEVICE static void FlushLine(__gm__ uint32_t* ptr)
    {
        AscendC::GlobalTensor<uint32_t> line;
        line.SetGlobalBuffer(ptr);
        __asm__ __volatile__("" ::: "memory");
        AscendC::DataCacheCleanAndInvalid<
            uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(line);
        __asm__ __volatile__("" ::: "memory");
    }

    __gm__ uint32_t* words;
    uint32_t ranks;
};

struct Layout {
    uint32_t rankSize = 0;
    uint32_t fullK = 0;
    uint32_t localK = 0;
    uint32_t rowBytes = 0;
    uint32_t scaleK = 0;
    uint32_t n = 0;
    uint32_t m = 0;
    uint32_t chunkM = 0;
    uint32_t recvSlotRows = 0;
    uint32_t windowRows = 0;
    uint32_t windowCount = 0;
    uint32_t slotCount = 0;

    uint64_t txA = 0;
    uint64_t txScaleA = 0;
    uint64_t recvA = 0;
    uint64_t recvScaleA = 0;
    uint64_t ready = 0;
    uint64_t readyBytes = 0;
    uint64_t readyValues = 0;
    uint64_t symmetricBytes = 0;
    uint64_t heapBytes = 0;

    constexpr uint64_t BBytes() const { return uint64_t(rankSize) * rowBytes * n; }
    constexpr uint64_t ScaleBBytes() const { return uint64_t(rankSize) * scaleK * n; }
    constexpr uint64_t CBytes() const { return uint64_t(chunkM) * n * sizeof(uint16_t); }
};

inline void SizeRing(Layout& out, uint32_t slots, uint32_t remotePeers, uint64_t barrierBytes)
{
    const uint64_t txRows = uint64_t(slots) * remotePeers * out.recvSlotRows;
    const uint64_t rxRows = uint64_t(slots) * (out.rankSize - 1) * out.recvSlotRows;
    out.slotCount = slots;
    out.txScaleA = txRows * out.rowBytes;
    out.recvA = out.txScaleA + txRows * out.scaleK;
    out.recvScaleA = out.recvA + rxRows * out.rowBytes;
    out.ready = out.recvScaleA + rxRows * out.scaleK;
    out.readyBytes = RingControl::Bytes(out.rankSize);
    out.readyValues = AlignUp(out.ready + out.readyBytes, ALIGNMENT);
    out.symmetricBytes = AlignUp(out.readyValues + uint64_t(slots) * remotePeers * Ready::SLOT_BYTES, ALIGNMENT);
    const uint64_t heap = AlignUp(out.symmetricBytes + barrierBytes + 16 * MIB, HEAP_GRANULARITY);
    out.heapBytes = heap < 64 * MIB ? 64 * MIB : heap;
}

template <bool IsQuantized>
inline bool MakeLayout(
    uint32_t m, uint32_t n, uint32_t localK, uint32_t rankSize, uint32_t windowRows, Layout& out,
    uint32_t groupSize = MAX_LOCAL_DEVICES, uint32_t requestedSlots = DEFAULT_RING_SLOTS)
{
    out = {};
    constexpr uint32_t elementBytes = IsQuantized ? sizeof(uint8_t) : sizeof(uint16_t);
    if (rankSize < 2 || rankSize > MAX_RANKS || groupSize == 0 || groupSize > MAX_LOCAL_DEVICES || m == 0 ||
        m % rankSize != 0 || n == 0 || n % 16 != 0 || localK == 0 || windowRows == 0 || windowRows % 256 != 0 ||
        localK > UINT32_MAX / rankSize || localK > UINT32_MAX / windowRows / elementBytes ||
        (IsQuantized && localK % 64 != 0) || requestedSlots < 2) {
        return false;
    }
    const uint32_t localPeers = groupSize < rankSize ? groupSize : rankSize;
#ifdef CATCCOS_UDMA_ONLY
    if (localPeers != rankSize) {
        return false;
    }
#endif
    if (rankSize % localPeers != 0 || rankSize / localPeers > 2) {
        return false;
    }
    const uint64_t chunkM = m / rankSize;
    constexpr uint32_t tileRows = 256;
    if (uint64_t(rankSize) * localK * elementBytes > UINT64_MAX / n ||
        ((chunkM + tileRows - 1) / tileRows) * ((uint64_t(n) + 255) / 256) > UINT32_MAX) {
        return false;
    }
    out.rankSize = rankSize;
    out.fullK = rankSize * localK;
    out.localK = localK;
    out.rowBytes = localK * elementBytes;
    out.scaleK = IsQuantized ? localK / 32 : 0;
    out.n = n;
    out.m = m;
    out.chunkM = static_cast<uint32_t>(chunkM);
    out.windowRows = windowRows;
    out.windowCount = static_cast<uint32_t>((chunkM + windowRows - 1) / windowRows);
    const uint32_t stride = IsQuantized ? out.scaleK : out.rowBytes;
    const uint64_t rows = AlignUp(windowRows, ALIGNMENT / Gcd(ALIGNMENT, stride));
    if (rows > UINT32_MAX) {
        return false;
    }
    out.recvSlotRows = static_cast<uint32_t>(rows);

    const uint32_t remotePeers = rankSize - localPeers;
    const uint64_t barrierBytes = Comm::Kernel::HierarchicalBarrier::GetWorkspaceSize({0, rankSize, localPeers, 0});
    const uint64_t bytesPerSlot = uint64_t(remotePeers + rankSize - 1) * rows * (out.rowBytes + out.scaleK) +
                                  uint64_t(remotePeers) * Ready::SLOT_BYTES;
    const uint64_t overhead = RingControl::Bytes(rankSize) + 2 * ALIGNMENT + barrierBytes + 16 * MIB + HEAP_GRANULARITY;
    if (requestedSlots > (UINT64_MAX - overhead) / bytesPerSlot) {
        return false;
    }
    SizeRing(out, requestedSlots, remotePeers, barrierBytes);
    return true;
}

} // namespace Catccos::DGemm::Kernel::AllToAllMatmul

namespace Catccos::DGemm::Kernel {

struct Bf16AllToAllMatmulArguments {
    Catlass::GemmCoord problemShape; // (M, N, localK)。
    uint32_t rankIdx;
    uint32_t rankSize;
    uint32_t windowRows;
    GM_ADDR ptrA;
    GM_ADDR ptrB;
    GM_ADDR ptrC;
    GM_ADDR ptrSymmetric;
    uint32_t baseTicket = 0;
    uint32_t requestedSlots = AllToAllMatmul::DEFAULT_RING_SLOTS;
};

struct MxFp8AllToAllMatmulArguments {
    Catlass::GemmCoord problemShape;
    uint32_t rankIdx;
    uint32_t rankSize;
    uint32_t windowRows;
    GM_ADDR ptrA;
    GM_ADDR ptrB;
    GM_ADDR ptrScaleA;
    GM_ADDR ptrScaleB;
    GM_ADDR ptrC;
    GM_ADDR ptrSymmetric;
    uint32_t baseTicket = 0;
    uint32_t requestedSlots = AllToAllMatmul::DEFAULT_RING_SLOTS;
};

template <class BlockMmad, bool IsQuantized>
struct AllToAllMatmulScaleParams {
    using TensorA = Catlass::EmptyClass;
    using TensorB = Catlass::EmptyClass;
};

template <class BlockMmad>
struct AllToAllMatmulScaleParams<BlockMmad, true> {
    using ElementA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using ElementB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using TensorA = AscendC::GlobalTensor<ElementA>;
    using TensorB = AscendC::GlobalTensor<ElementB>;
    using LayoutTagB = typename BlockMmad::TileCopy::LayoutTagB;

    GM_ADDR ptrSourceA;
    __gm__ ElementA* ptrRecvA;
    __gm__ ElementB* ptrB;
    decltype(tla::MakeMxScaleLayout<ElementB, LayoutTagB, true>(0U, 0U)) layoutB;
};

template <class BlockMmad_, class BlockComm_, class BlockCommScheduler_, bool IsQuantized>
class Ascend950AllToAllMatmul {
public:
    using BlockMmad = BlockMmad_;
    using BlockComm = BlockComm_;
    using BlockCommScheduler = BlockCommScheduler_;
    using Arguments = std::conditional_t<IsQuantized, MxFp8AllToAllMatmulArguments, Bf16AllToAllMatmulArguments>;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using ElementB = typename BlockMmad::ElementB;
    using ElementC = typename BlockMmad::ElementC;
    using ElementComm = typename BlockComm::ElementSrc;
    using LayoutB = typename BlockMmad::LayoutB;
    using LayoutTagB = typename BlockMmad::TileCopy::LayoutTagB;
    using Ready = Comm::Tile::TileHierarchicalReady;
    static_assert(sizeof(ElementComm) == 1, "Transport offsets use byte units");

    static constexpr uint32_t TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t TILE_N = tla::get<1>(L1TileShape{});

private:
    using Layout = AllToAllMatmul::Layout;
    using ScaleParams = AllToAllMatmulScaleParams<BlockMmad, IsQuantized>;

    CATLASS_HOST_DEVICE static GM_ADDR SymmetricAt(const Arguments& args, uint64_t offset)
    {
        return args.ptrSymmetric + offset;
    }

    CATLASS_HOST_DEVICE static ScaleParams MakeScaleParams(const Arguments& args, const Layout& layout)
    {
        if constexpr (IsQuantized) {
            using ScaleA = typename ScaleParams::ElementA;
            using ScaleB = typename ScaleParams::ElementB;
            return {
                args.ptrScaleA, reinterpret_cast<__gm__ ScaleA*>(SymmetricAt(args, layout.recvScaleA)),
                reinterpret_cast<__gm__ ScaleB*>(args.ptrScaleB),
                tla::MakeMxScaleLayout<ScaleB, LayoutTagB, true>(layout.fullK / 32, layout.n)};
        } else {
            return {};
        }
    }

    CATLASS_DEVICE static auto MakeScaleBTensor(typename ScaleParams::TensorB& gmScaleB, ScaleParams& scales)
    {
        if constexpr (IsQuantized) {
            gmScaleB.SetGlobalBuffer(scales.ptrB);
            return tla::MakeTensor(gmScaleB, scales.layoutB, Catlass::Arch::PositionGM{});
        } else {
            return Catlass::EmptyClass{};
        }
    }

public:
    struct Params {
        uint32_t chunkM;
        uint32_t recvSlotRows;
        uint32_t fullK;
        uint32_t localK;
        uint32_t n;
        uint32_t rankIdx;
        uint32_t rankSize;
        uint32_t windowRows;
        uint32_t slotCount;
        uint32_t windowCount;
        uint32_t baseTicket = 0;

        __gm__ ElementComm* ptrSourceA;
        __gm__ ElementComm* ptrTxA;
        __gm__ ElementComm* ptrTxScaleA;
        __gm__ ElementA* ptrRecvA;
        __gm__ ElementB* ptrB;
        __gm__ ElementC* ptrC;
        GM_ADDR ptrReady;
        __gm__ uint32_t* ptrReadyValues;
        LayoutB layoutB;
        decltype(tla::MakeLayoutFromTag(Catlass::layout::RowMajor(0U, 0U, 0U))) layoutC;
        ScaleParams scales;

        CATLASS_HOST_DEVICE Params() = default;

        CATLASS_HOST_DEVICE Params(const Arguments& args, const Layout& layout)
            : chunkM(layout.chunkM),
              recvSlotRows(layout.recvSlotRows),
              fullK(layout.fullK),
              localK(layout.localK),
              n(layout.n),
              rankIdx(args.rankIdx),
              rankSize(args.rankSize),
              windowRows(layout.windowRows),
              slotCount(layout.slotCount),
              windowCount(layout.windowCount),
              baseTicket(args.baseTicket),
              ptrSourceA(reinterpret_cast<__gm__ ElementComm*>(args.ptrA)),
              ptrTxA(reinterpret_cast<__gm__ ElementComm*>(SymmetricAt(args, layout.txA))),
              ptrTxScaleA(reinterpret_cast<__gm__ ElementComm*>(SymmetricAt(args, layout.txScaleA))),
              ptrRecvA(reinterpret_cast<__gm__ ElementA*>(SymmetricAt(args, layout.recvA))),
              ptrB(reinterpret_cast<__gm__ ElementB*>(args.ptrB)),
              ptrC(reinterpret_cast<__gm__ ElementC*>(args.ptrC)),
              ptrReady(SymmetricAt(args, layout.ready)),
              ptrReadyValues(reinterpret_cast<__gm__ uint32_t*>(SymmetricAt(args, layout.readyValues))),
              layoutB(tla::MakeLayoutFromTag(LayoutTagB{fullK, n})),
              layoutC(tla::MakeLayoutFromTag(Catlass::layout::RowMajor{chunkM, n, n})),
              scales(MakeScaleParams(args, layout))
        {}
    };

    static size_t GetWorkspaceSize(const Arguments&) { return 0; }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* = nullptr)
    {
        Layout layout;
        const bool validWorkspace = args.ptrSymmetric != nullptr &&
                                    reinterpret_cast<uintptr_t>(args.ptrSymmetric) % AllToAllMatmul::ALIGNMENT == 0;
        if (args.rankSize < 2) {
            throw std::invalid_argument("AllToAll MatMul requires at least 2 ranks");
        }
        if (args.rankIdx >= args.rankSize || !validWorkspace) {
            throw std::invalid_argument("invalid rank index or missing/unaligned symmetric ring workspace");
        }
        if (!AllToAllMatmul::MakeLayout<IsQuantized>(
                args.problemShape.m(), args.problemShape.n(), args.problemShape.k(), args.rankSize, args.windowRows,
                layout, BlockCommScheduler::GROUP_SIZE, args.requestedSlots)) {
            throw std::invalid_argument("invalid AllToAll MatMul layout or slot count");
        }
        if constexpr (IsQuantized) {
            if constexpr (BlockMmad::L1_SCALE_FACTOR_K > 1) {
                if (layout.localK % (BlockMmad::L1_TILE_K * BlockMmad::L1_SCALE_FACTOR_K) != 0) {
                    throw std::invalid_argument("MX scale grouping must stay within each source K segment");
                }
            }
        }
        if (uint64_t(args.baseTicket) + layout.windowCount > UINT32_MAX) {
            throw std::invalid_argument("reset the window control area on all ranks before ticket overflow");
        }
        return Params(args, layout);
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);

    template <class Element>
    struct WindowSources {
        __gm__ Element* local;
        __gm__ Element* received;
        uint32_t selfRank;
        const Ready& ready;
        uint32_t ticket;
        mutable uint64_t seenSources = 0;

        CATLASS_DEVICE WindowSources(
            __gm__ Element* input, __gm__ Element* recv, uint32_t rank, uint64_t localRow, uint64_t recvRow,
            uint32_t rowElements, const Ready& ready, uint32_t ticket)
            : local(input + localRow * rowElements),
              received(recv + recvRow * rowElements),
              selfRank(rank),
              ready(ready),
              ticket(ticket)
        {}

        CATLASS_DEVICE uint32_t SourceRank(uint32_t index) const
        {
            if (index == 0) {
                return selfRank;
            }
            return index <= selfRank ? index - 1 : index;
        }

        CATLASS_DEVICE auto ForRank(uint32_t rank, uint64_t rankElements) const
        {
            AscendC::GlobalTensor<Element> tensor;
            if (rank == selfRank) {
                tensor.SetGlobalBuffer(local);
            } else {
                const uint64_t mask = uint64_t(1) << rank;
                if ((seenSources & mask) == 0) {
                    ready.WaitSource(rank, ticket);
                    seenSources |= mask;
                }
                const uint32_t remoteIndex = rank < selfRank ? rank : rank - 1;
                tensor.SetGlobalBuffer(received + remoteIndex * rankElements);
            }
            return tensor;
        }
    };

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params& params)
    {
        Catlass::Arch::Resource<ArchTag> resource;
        BlockMmad blockMmad(resource);
        AllToAllMatmul::RingControl ctrl(params.ptrReady, params.rankSize);
        Ready ready(params.ptrReady, params.rankIdx, params.rankSize);
        AscendC::GlobalTensor<ElementB> gmB;
        AscendC::GlobalTensor<ElementC> gmC;
        typename ScaleParams::TensorB gmScaleB;
        gmB.SetGlobalBuffer(params.ptrB);
        gmC.SetGlobalBuffer(params.ptrC);

        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Catlass::Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Catlass::Arch::PositionGM{});
        auto tensorScaleB = MakeScaleBTensor(gmScaleB, params.scales);
        const uint32_t core = AscendC::GetBlockIdx();
        const uint32_t cores = AscendC::GetBlockNum();
        const uint32_t tileCols = (params.n - 1) / TILE_N + 1;
        const auto tailSchedule =
            AllToAllMatmul::TailSchedule::Make(params.chunkM, params.n, params.windowRows, TILE_M, TILE_N, cores);
        for (uint32_t w = 0; w < params.windowCount; ++w) {
            const uint32_t ticket = params.baseTicket + w + 1;
            const uint32_t slot = (ticket - 1) % params.slotCount;
            const uint32_t firstRow = w * params.windowRows;
            const uint32_t windowRows = ::Min(params.chunkM - firstRow, params.windowRows);
            const uint64_t localRow = static_cast<uint64_t>(params.rankIdx) * params.chunkM + firstRow;
            const uint64_t recvRow = static_cast<uint64_t>(slot) * (params.rankSize - 1) * params.recvSlotRows;
            WindowSources<ElementA> aWindow(
                reinterpret_cast<__gm__ ElementA*>(params.ptrSourceA), params.ptrRecvA, params.rankIdx, localRow,
                recvRow, params.localK, ready, ticket);
            if constexpr (IsQuantized) {
                blockMmad.InvalidateCachedA();
            }

            const uint64_t beginTile = static_cast<uint64_t>(firstRow / TILE_M) * tileCols;
            const bool lastWindow = w + 1 == params.windowCount;
            const uint32_t tileRows = lastWindow ? tailSchedule.tileRows : (windowRows - 1) / TILE_M + 1;
            const uint64_t endTile = beginTile + static_cast<uint64_t>(tileRows) * tileCols;
            const uint32_t firstCore = lastWindow ? tailSchedule.firstCore : beginTile % cores;
            const uint32_t tileStep = lastWindow ? tailSchedule.activeCores : cores;
            const uint32_t rowTile = lastWindow ? tailSchedule.rowTile : TILE_M;
            const uint32_t extraRowTiles = lastWindow ? tailSchedule.extraRowTiles : 0;
            const uint32_t offset = (core + cores - firstCore) % cores;
            const uint64_t firstTile = offset < tileStep ? beginTile + offset : endTile;
            if (firstTile >= endTile) {
                ctrl.PublishDone(core, ticket);
                continue;
            }
            Catlass::Gemm::Block::GemmIdentityBlockSwizzle<1, 1> scheduler(
                {windowRows, params.n, params.fullK}, {TILE_M, TILE_N}, {tileRows, tileCols});
            for (uint64_t tileId = firstTile; tileId < endTile; tileId += tileStep) {
                const auto coord = scheduler.GetBlockCoord(static_cast<uint32_t>(tileId - beginTile));
                const uint32_t row = coord.m() * rowTile + ::Min(coord.m(), extraRowTiles) * 16;
                const uint32_t col = coord.n() * TILE_N;
                const uint32_t rows = ::Min(windowRows - row, rowTile + (coord.m() < extraRowTiles ? 16 : 0));
                const uint32_t cols = ::Min(params.n - col, TILE_N);
                auto bTile = GetTile(tensorB, tla::MakeCoord(0U, col), tla::MakeShape(params.fullK, cols));
                auto cTile = GetTile(tensorC, tla::MakeCoord(firstRow + row, col), tla::MakeShape(rows, cols));
                const Catlass::GemmCoord shape{rows, cols, params.fullK};
                if constexpr (IsQuantized) {
                    using ScaleA = typename ScaleParams::ElementA;
                    const uint32_t scaleK = params.localK / 32;
                    WindowSources<ScaleA> scaleWindow(
                        reinterpret_cast<__gm__ ScaleA*>(params.scales.ptrSourceA), params.scales.ptrRecvA,
                        params.rankIdx, localRow, recvRow, scaleK, ready, ticket);
                    auto scaleBTile =
                        GetTile(tensorScaleB, tla::MakeCoord(0U, col), tla::MakeShape(params.fullK / 32, cols));
                    blockMmad(
                        aWindow, scaleWindow, bTile, cTile, shape, row, params.recvSlotRows, params.localK,
                        params.localK, scaleK, scaleK, scaleBTile);
                } else {
                    blockMmad(aWindow, bTile, cTile, shape, row, params.recvSlotRows, params.localK);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            ctrl.PublishDone(core, ticket);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params& params)
    {
        const uint32_t core = AscendC::GetBlockIdx();
        if (core == params.rankIdx || core > params.rankSize) {
            return;
        }
        RingControl ctrl(params.ptrReady, params.rankSize);
        const uint32_t previous = params.baseTicket;
        const uint32_t last = previous + params.windowCount;
        if (core == params.rankSize) {
            uint32_t frontier = ctrl.ReadFrontier();
            uint32_t releasedTicket = ctrl.ReadFree();
            for (uint32_t i = 0; i < params.windowCount; ++i) {
                const uint32_t ticket = previous + i + 1;
                do {
                    if (frontier < ticket && ctrl.TryPublishFrontier(params.rankIdx, ticket)) {
                        frontier = ticket;
                    }
                    if (releasedTicket < frontier) {
                        ctrl.ReleaseConsumed(frontier, releasedTicket);
                    }
                } while (frontier < ticket);
            }
            while (releasedTicket < last) {
                ctrl.ReleaseConsumed(frontier, releasedTicket);
            }
        } else {
            CommResource resource;
            Ready ready(params.ptrReady, params.rankIdx, params.rankSize);
            const BlockCommScheduler route({params.windowRows, params.localK, params.rankSize}, params.rankIdx, core);
            const auto transport = route.GetTransport();
            SenderProgress progress{previous, 0};
            for (uint32_t i = 0; i < params.windowCount; ++i) {
                SendWindow(params, resource, ctrl, ready, core, transport, i, last, progress);
            }
#ifndef CATCCOS_UDMA_ONLY
            if (transport == detail::CopyTransport::Rdma && progress.quietThrough < last) {
                aclshmemx_roce_qp_quiet(core, 0, Scratch(resource), 0);
            }
#endif
        }
    }

private:
    using RingControl = AllToAllMatmul::RingControl;
    using CommResource = Catlass::Arch::Resource<typename BlockComm::ArchTag>;

    struct SenderProgress {
        uint32_t quietThrough;
        uint32_t remoteFree;
    };

    struct WindowData {
        __gm__ ElementComm* a;
        __gm__ ElementComm* scale;

        CATLASS_DEVICE WindowData AtRow(uint64_t row, uint32_t localK) const
        {
            WindowData view{a + row * localK * sizeof(ElementA), nullptr};
            if constexpr (IsQuantized) {
                view.scale = scale + row * (localK / 32);
            }
            return view;
        }
    };

    CATLASS_DEVICE static __ubuf__ uint32_t* Scratch(CommResource& resource)
    {
        return reinterpret_cast<__ubuf__ uint32_t*>(resource.ubBuf.template GetBufferByByte<uint32_t>(0).GetPhyAddr());
    }

    CATLASS_DEVICE static void WaitForCredit(
        RingControl& ctrl, uint32_t peer, detail::CopyTransport transport, __ubuf__ uint32_t* scratch,
        uint32_t required, uint32_t postedThrough, SenderProgress& progress)
    {
        auto local = ctrl.CreditPtr(peer);
        while (progress.remoteFree < required) {
            if (transport == detail::CopyTransport::Udma) {
                aclshmemx_udma_qp_get_nbi<uint32_t>(local, ctrl.FreePtr(), scratch, 1, peer, 0, 0);
                aclshmemx_udma_qp_quiet(peer, 0);
            }
#ifndef CATCCOS_UDMA_ONLY
            else {
                aclshmemx_roce_qp_get_nbi<uint32_t>(local, ctrl.FreePtr(), scratch, 1, peer, 0, 0);
                aclshmemx_roce_qp_quiet(peer, 0, scratch, 0);
                progress.quietThrough = postedThrough;
            }
#endif
            progress.remoteFree = RingControl::Load(local);
        }
    }

    CATLASS_DEVICE static void SendWindow(
        const Params& params, CommResource& resource, RingControl& ctrl, Ready& ready, uint32_t peer,
        detail::CopyTransport transport, uint32_t window, uint32_t last, SenderProgress& progress)
    {
        const uint32_t begin = window * params.windowRows;
        const uint32_t rows = ::Min(params.chunkM - begin, params.windowRows);
        const uint32_t ticket = params.baseTicket + window + 1;
        const uint32_t slot = (ticket - 1) % params.slotCount;
        const uint32_t rxPeer = params.rankIdx < peer ? params.rankIdx : params.rankIdx - 1;
        const uint64_t rxRow = (static_cast<uint64_t>(slot) * (params.rankSize - 1) + rxPeer) * params.recvSlotRows;
        WindowData input{params.ptrSourceA, nullptr};
        WindowData rx{reinterpret_cast<__gm__ ElementComm*>(params.ptrRecvA), nullptr};
        if constexpr (IsQuantized) {
            input.scale = reinterpret_cast<__gm__ ElementComm*>(params.scales.ptrSourceA);
            rx.scale = reinterpret_cast<__gm__ ElementComm*>(params.scales.ptrRecvA);
        }
        auto source = input.AtRow(static_cast<uint64_t>(peer) * params.chunkM + begin, params.localK);
        __gm__ uint32_t* readyValue = nullptr;
#ifndef CATCCOS_UDMA_ONLY
        if (transport == detail::CopyTransport::Rdma) {
            constexpr uint32_t group = BlockCommScheduler::GROUP_SIZE;
            const uint32_t txPeer = peer < (params.rankIdx / group) * group ? peer : peer - group;
            const uint64_t txRow =
                (static_cast<uint64_t>(slot) * (params.rankSize - group) + txPeer) * params.recvSlotRows;
            const WindowData txBase{params.ptrTxA, params.ptrTxScaleA};
            const auto tx = txBase.AtRow(txRow, params.localK);
            CopyPayload(params, resource, params.rankIdx, rows, source, tx);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            source = tx;
            readyValue = params.ptrReadyValues +
                         (static_cast<uint64_t>(txPeer) * params.slotCount + slot) * RingControl::SLOT_WORDS;
            RingControl::Store(readyValue, ticket);
        }
#endif

        auto scratch = Scratch(resource);
        if (ticket > params.slotCount) {
            WaitForCredit(ctrl, peer, transport, scratch, ticket - params.slotCount, ticket - 1, progress);
        }
#ifndef CATCCOS_UDMA_ONLY
        if (transport == detail::CopyTransport::Rdma && ticket < last && ticket >= params.slotCount &&
            ticket - params.slotCount + 1 > progress.quietThrough) {
            aclshmemx_roce_qp_quiet(peer, 0, scratch, 0);
            progress.quietThrough = ticket - 1;
        }
#endif
        CopyPayload(params, resource, peer, rows, source, rx.AtRow(rxRow, params.localK));
        ready.Notify(peer, transport, ticket, 1, scratch, 0, readyValue);
    }

    CATLASS_DEVICE static void CopyPayload(
        const Params& params, CommResource& resource, uint32_t peer, uint32_t rows, WindowData src, WindowData dst)
    {
        CopyWindow(params, resource, peer, rows, params.localK * sizeof(ElementA), src.a, dst.a);
        if constexpr (IsQuantized) {
            CopyWindow(params, resource, peer, rows, params.localK / 32, src.scale, dst.scale);
        }
    }

    CATLASS_DEVICE static void CopyWindow(
        const Params& params, CommResource& resource, uint32_t peer, uint32_t rows, uint32_t columns,
        __gm__ ElementComm* src, __gm__ ElementComm* dst)
    {
        const BlockCommScheduler scheduler({rows, columns, params.rankSize}, params.rankIdx, peer);
        typename BlockComm::Params blockParams{};
        if constexpr (BlockComm::IsDynamic) {
            blockParams.blockShape = scheduler.GetActualBlockShape({0U, 0U});
        }
        BlockComm commBlock(resource, blockParams);
        AscendC::GlobalTensor<ElementComm> source, destination;
        source.SetGlobalBuffer(src);
        destination.SetGlobalBuffer(dst);
        const Catlass::layout::RowMajor layout{rows, columns};
        for (uint32_t index = 0; index < scheduler.GetCoreLoop(); ++index) {
            const auto coord = scheduler.GetBlockCoord(index);
            const Catlass::MatrixCoord blockCoord{coord.row(), coord.column()};
            const auto offset = scheduler.GetBlockOffsetInRank(blockCoord);
            const auto shape = scheduler.GetActualBlockShape(blockCoord);
            const auto blockLayout = layout.GetTileLayout(shape);
            commBlock(
                source[layout.GetOffset(offset)], blockLayout, destination[layout.GetOffset(offset)], blockLayout,
                shape, coord.rank(), scheduler.GetTransport(), 1, BlockComm::RdmaCompletion::Deferred);
        }
    }
};

template <class BlockMmad, class BlockComm, class BlockCommScheduler>
using Ascend950MxFp8AllToAllMatmul = Ascend950AllToAllMatmul<BlockMmad, BlockComm, BlockCommScheduler, true>;

template <class BlockMmad, class BlockComm, class BlockCommScheduler>
using Ascend950Bf16AllToAllMatmul = Ascend950AllToAllMatmul<BlockMmad, BlockComm, BlockCommScheduler, false>;

} // namespace Catccos::DGemm::Kernel

#endif // CATCCOS_DGEMM_KERNEL_ASCEND950_ALLTOALL_MATMUL_FUSED_HPP
