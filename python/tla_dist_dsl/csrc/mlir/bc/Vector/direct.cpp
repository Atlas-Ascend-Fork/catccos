// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Reuse the pinned upstream TLA device ABI instead of duplicating it here.
#include "dma_common.h"

#include "shmem.h"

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
}
