# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CATCCOS collective carrier modes and the internal UDMA state metadata."""

from dataclasses import dataclass, replace
from catlass.compiler_metadata import KernelRuntimeMetadata

from ._shmem_contract import STATE_ABI

METADATA_ABI = 3

PROTOCOL_ABI = "udma-dissemination-u64-ge-v1"
SINGLE_MIX_AIV = "mix_aiv_1_0"
AIV_MTE = "aiv_mte_sync"
PAIRED_MTE = {"mix_mte_1_1": 1, "mix_mte_1_2": 2}
SYNC_MODES = {SINGLE_MIX_AIV, AIV_MTE, *PAIRED_MTE}


@dataclass(frozen=True)
class SyncKernelRuntimeMetadata(KernelRuntimeMetadata):
    sync_state_abi: int = 0
    sync_state_tail_bytes: int = 0
    collective_transports: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("invalid synchronization metadata")
        values = dict(data)
        transports = values.get("collective_transports")
        if not isinstance(transports, (list, tuple)):
            raise ValueError("missing collective transport metadata")
        values["collective_transports"] = tuple(transports)
        return super().from_dict(values)

    @property
    def is_mixed(self) -> bool:
        return self.kernel_mode in {"mix", *PAIRED_MTE}

    def validate(self) -> None:
        state_class = type(self.sync_state_abi)
        tail_class = type(self.sync_state_tail_bytes)
        if (
            not isinstance(self.sync_state_abi, int)
            or state_class is not int
            or self.sync_state_abi not in (0, STATE_ABI)
            or not isinstance(self.sync_state_tail_bytes, int)
            or tail_class is not int
            or self.sync_state_tail_bytes != (8 if self.sync_state_abi else 0)
        ):
            raise ValueError("invalid internal synchronization state ABI")
        transports = self.collective_transports
        if not isinstance(transports, tuple):
            raise ValueError("invalid collective transport/state metadata")
        for value in transports:
            actual_class = type(value)
            if not isinstance(value, str) or actual_class is not str or value not in ("auto", "mte", "rdma", "udma"):
                raise ValueError("invalid collective transport/state metadata")
        if tuple(value for value in ("auto", "mte", "rdma", "udma") if value in transports) != transports or (
            "udma" in transports
        ) != bool(self.sync_state_abi):
            raise ValueError("invalid collective transport/state metadata")
        if bool(transports) != (self.kernel_mode in SYNC_MODES):
            raise ValueError("collective transports require an explicit collective launch carrier")
        if "auto" in transports and self.kernel_mode != SINGLE_MIX_AIV:
            raise ValueError("AUTO requires the single-side MIX_AIV_1_0 carrier")
        if self.kernel_mode == AIV_MTE and transports != ("mte",):
            raise ValueError("the pure AIV software carrier supports only MTE collectives")
        if self.kernel_mode in {"aic", "aiv", "mix"}:
            KernelRuntimeMetadata.validate(self)
            return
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
        if isinstance(data, dict) and (data.get("kernel_mode") in SYNC_MODES or "sync_state_abi" in data)
        else KernelRuntimeMetadata
    )
    return cls.from_dict(data)
