// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "dma_common.h"
#include "catlass/arch/arch.hpp"
#include "shmem.h"

namespace tla_dist_sync {
enum class Route { Standard, Mte, Roce, Udma };
CATLASS_DEVICE constexpr bool routeAllowed(bool mte, bool base, bool roce, bool udma, Route route)
{
    switch (route) {
        case Route::Mte:
            return mte && base;
        case Route::Roce:
            return roce;
        case Route::Udma:
            return udma;
        default:
            return (!mte || base) && ((mte && base) || roce);
    }
}
CATLASS_DEVICE constexpr bool signalAllowed(bool mte, bool base, bool roce, bool add, bool owner)
{
    return (!mte || base) && ((mte && base) || (!add && roce && owner));
}
CATLASS_DEVICE constexpr bool resourcesAllowed(int64_t offset, uint32_t size, uint32_t event)
{
    return offset == 192 * 1024 && size == 16 * 1024 && event == 0;
}
} // namespace tla_dist_sync

// The mixed helper template selects MIX header implementations without running
// ccec's mixed-kernel transformation on these plain C ABI exports.
// Fail rather than silently compile SHMEM's software core barrier.
#if defined(TLA_DIST_REQUIRE_MIX_SYNC) && !defined(__CCE_AICORE_ENABLE_MIX__)
#error "MIX SHMEM bitcode requires __CCE_AICORE_ENABLE_MIX__ for hardware synchronization"
#endif

// CATLASS_DEVICE provides inline/always-inline/device attributes for header ODR.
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
