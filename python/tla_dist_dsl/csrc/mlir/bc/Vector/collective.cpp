// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "shmem.h"

// The mixed helper template selects MIX header implementations without running
// ccec's mixed-kernel transformation on these plain C ABI exports.
// Fail rather than silently compile SHMEM's software core barrier.
#if defined(TLA_DIST_REQUIRE_MIX_SYNC) && !defined(__CCE_AICORE_ENABLE_MIX__)
#error "MIX SHMEM bitcode requires __CCE_AICORE_ENABLE_MIX__ for hardware synchronization"
#endif

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

[aicore] __attribute__((always_inline)) void shmem_barrier_all_vec() { aclshmemx_barrier_all_vec(); }

#endif
}
