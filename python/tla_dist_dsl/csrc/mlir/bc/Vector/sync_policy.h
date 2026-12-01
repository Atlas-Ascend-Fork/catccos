// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include <cstdint>
namespace tla_dist_sync {
enum class Route { Standard, Mte, Roce, Udma };
#if defined(__NPU_ARCH__)
__aicore__
#endif
    constexpr bool
    routeAllowed(bool mte, bool base, bool roce, bool udma, Route route)
{
    if (route == Route::Mte)
        return mte && base;
    if (route == Route::Roce)
        return roce;
    if (route == Route::Udma)
        return udma;
    return (!mte || base) && ((mte && base) || roce);
}
#if defined(__NPU_ARCH__)
__aicore__
#endif
    constexpr bool
    signalAllowed(bool mte, bool base, bool roce, bool add, bool owner)
{
    return (!mte || base) && ((mte && base) || (!add && roce && owner));
}
#if defined(__NPU_ARCH__)
__aicore__
#endif
    constexpr bool
    resourcesAllowed(int64_t offset, uint32_t size, uint32_t event)
{
    return offset == 192 * 1024 && size == 16 * 1024 && event == 0;
}
} // namespace tla_dist_sync
