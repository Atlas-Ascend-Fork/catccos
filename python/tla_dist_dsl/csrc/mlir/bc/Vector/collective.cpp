// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "sync_common.h"

extern "C" {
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
}
