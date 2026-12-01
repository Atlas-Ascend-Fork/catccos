# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CATCCOS extension of the pinned structured metadata schema for one AIV side."""

from dataclasses import dataclass, replace
from catlass.compiler_metadata import KernelRuntimeMetadata

METADATA_ABI = 2
SINGLE_MIX_AIV = "mix_aiv_1_0"
AIV_MTE = "aiv_mte_sync"
PAIRED_MTE = {"mix_mte_1_1": 1, "mix_mte_1_2": 2}
SYNC_MODES = {SINGLE_MIX_AIV, AIV_MTE, *PAIRED_MTE}


@dataclass(frozen=True)
class SyncKernelRuntimeMetadata(KernelRuntimeMetadata):
    @property
    def is_mixed(self) -> bool:
        return self.kernel_mode in {"mix", *PAIRED_MTE}

    def validate(self) -> None:
        if self.kernel_mode in PAIRED_MTE:
            if self.aiv_subblock_count != PAIRED_MTE[self.kernel_mode]:
                raise ValueError("MTE mixed launch ratio does not match its structured mode")
            KernelRuntimeMetadata.validate(replace(self, kernel_mode="mix"))
            return
        if self.kernel_mode not in (SINGLE_MIX_AIV, AIV_MTE):
            raise ValueError("expected the explicit MIX_AIV_1_0 metadata mode")
        # Validate every upstream field, including exact schema and AIV ratio,
        # while keeping is_mixed=False: no AIC function is launched.
        KernelRuntimeMetadata.validate(replace(self, kernel_mode="aiv"))


def parse_runtime_metadata(data):
    cls = (
        SyncKernelRuntimeMetadata
        if isinstance(data, dict) and data.get("kernel_mode") in SYNC_MODES
        else KernelRuntimeMetadata
    )
    return cls.from_dict(data)
