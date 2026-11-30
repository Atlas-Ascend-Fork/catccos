# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare MegaMoE weights before kernel launch."""


def prepare_gmm1_weights(weights, scales, layout):
    """Prepare DSL FP4 NZ weights and E8M0 scales for the actual batch size.

    Inputs use the planar [gate | up] column order and the GmmLayout strides.
    Run this once per weight update, outside the timed kernel launch.
    """
    if not layout.decode:
        return weights, scales
    gmm = layout.gmm1
    fused_weights, fused_scales = weights.clone(), scales.clone()
    # N in NZ consists of 16-column blocks. Each 128-column half spans 8 blocks.
    nz = weights[: gmm.experts, : gmm.weight_bytes].reshape(
        gmm.experts, gmm.k // 32, 2, layout.intermediate // 128, 8, 16, 16
    )
    fused_weights[: gmm.experts, : gmm.weight_bytes] = nz.transpose(2, 3).reshape(gmm.experts, gmm.weight_bytes)
    sf = scales[: gmm.experts, : gmm.n * gmm.scale_groups].reshape(
        gmm.experts, 2, layout.intermediate // 128, 128, gmm.scale_groups
    )
    fused_scales[: gmm.experts, : gmm.n * gmm.scale_groups] = sf.transpose(1, 2).reshape(
        gmm.experts, gmm.n * gmm.scale_groups
    )
    return fused_weights, fused_scales
