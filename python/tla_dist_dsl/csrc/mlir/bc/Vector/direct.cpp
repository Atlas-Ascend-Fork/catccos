// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Reuse the pinned upstream TLA device ABI instead of duplicating it here.
#include "sync_common.h"

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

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

#endif
static CATLASS_DEVICE int tlaDistCompare(int cmp)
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
}
