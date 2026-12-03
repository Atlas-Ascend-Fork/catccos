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

from ._shmem_contract import STATE_ABI, exact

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
        transports = self.collective_transports
        routes = ("auto", "mte", "rdma", "udma")
        if not isinstance(transports, tuple) or any(not exact(value, str) for value in transports):
            raise ValueError("invalid collective transport metadata")
        valid_state = (
            exact(self.sync_state_abi, int)
            and self.sync_state_abi in (0, STATE_ABI)
            and exact(self.sync_state_tail_bytes, int)
            and self.sync_state_tail_bytes == (8 if self.sync_state_abi else 0)
            and ("udma" in transports) == bool(self.sync_state_abi)
        )
        carriers = {
            SINGLE_MIX_AIV: ("aiv", 1),
            AIV_MTE: ("aiv", 1),
            **{mode: ("mix", ratio) for mode, ratio in PAIRED_MTE.items()},
        }
        native, ratio = carriers.get(self.kernel_mode, (self.kernel_mode, self.aiv_subblock_count))
        valid_carrier = (
            bool(transports) == (self.kernel_mode in carriers)
            and ("auto" not in transports or self.kernel_mode == SINGLE_MIX_AIV)
            and (self.kernel_mode != AIV_MTE or transports == ("mte",))
            and self.aiv_subblock_count == ratio
        )
        if (
            not valid_state
            or not valid_carrier
            or tuple(value for value in routes if value in transports) != transports
        ):
            raise ValueError("invalid collective carrier/transport/state ABI")
        # Validate every upstream field against the corresponding real carrier.
        KernelRuntimeMetadata.validate(replace(self, kernel_mode=native))


def parse_runtime_metadata(data):
    cls = (
        SyncKernelRuntimeMetadata
        if isinstance(data, dict) and (data.get("kernel_mode") in SYNC_MODES or "sync_state_abi" in data)
        else KernelRuntimeMetadata
    )
    return cls.from_dict(data)
