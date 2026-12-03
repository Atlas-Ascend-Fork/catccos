// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "sync_common.h"

namespace {
template <bool Barrier>
CATLASS_DEVICE void udmaOwner(uint64_t address, __gm__ aclshmem_device_host_state_t* state)
{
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
    AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        epochWord);
    if constexpr (Barrier)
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
// Route and operation are compile-time policies; the exported ABI stays stable.
template <TlaDistRoute Route, bool Barrier>
CATLASS_DEVICE void collective(uint64_t address = 0)
{
    auto* state = tlaDistCheckedState();
    if (!tlaDistCheckWorld(state, Route))
        return;
    if constexpr (Route == TlaDistRoute::Standard || Route == TlaDistRoute::Roce)
        if (!tlaDistResources(state, false))
            return;
    if constexpr (Route == TlaDistRoute::Udma)
        if (!address || address % 64) {
            trap();
            return;
        }
    if constexpr (Barrier || Route == TlaDistRoute::Roce || Route == TlaDistRoute::Udma)
        tlaDistCompleteLocal();
    if constexpr (Route == TlaDistRoute::Standard) {
        if constexpr (Barrier)
            aclshmem_barrier_all();
        else
            aclshmem_sync_all();
    } else if constexpr (Route == TlaDistRoute::Mte) {
        aclshmemx_sync_vec_all();
    } else {
        tlaDistLocalSync();
        if (AscendC::GetBlockIdx() == 0) {
            if constexpr (Route == TlaDistRoute::Udma)
                udmaOwner<Barrier>(address, state);
            else {
                auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(state->rdma_config.aclshmem_ub);
                if constexpr (Barrier)
                    aclshmemx_roce_barrier_all(scratch, state->rdma_config.sync_id);
                else
                    aclshmemx_roce_sync_all(scratch, state->rdma_config.sync_id);
            }
        }
        tlaDistLocalSync();
        dcci_entire_cache();
    }
}
} // namespace
// ABI adapters specialize the same algorithm, with no runtime route dispatch.
#define TLA_DIST_COLLECTIVES(Name, Route, Parameters, State)                                                  \
    extern "C"[aicore] __attribute__((always_inline, convergent)) void tla_dist_sync_all_##Name Parameters    \
    {                                                                                                         \
        collective<TlaDistRoute::Route, false>(State);                                                        \
    }                                                                                                         \
    extern "C"[aicore] __attribute__((always_inline, convergent)) void tla_dist_barrier_all_##Name Parameters \
    {                                                                                                         \
        collective<TlaDistRoute::Route, true>(State);                                                         \
    }
TLA_DIST_COLLECTIVES(auto, Standard, (), 0)
TLA_DIST_COLLECTIVES(mte, Mte, (), 0)
TLA_DIST_COLLECTIVES(rdma, Roce, (), 0)
TLA_DIST_COLLECTIVES(udma, Udma, (uint64_t state), state)
#undef TLA_DIST_COLLECTIVES
