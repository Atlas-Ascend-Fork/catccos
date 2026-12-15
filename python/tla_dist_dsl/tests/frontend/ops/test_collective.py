# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Team and world collective communication operations."""

from __future__ import annotations

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla
from catlass.execution_lowering import TlaLoweringError
from catlass.runtime import TlaCoreAPIError

from catccos import tla_dist


def test_barrier_all_requires_vector():
    @tla.kernel
    def kernel():
        tla_dist.barrier_all()

    with pytest.raises(TlaCoreAPIError, match="tla.vector"):
        kernel.dump_mlir()


def test_collective_team_and_world_routes():
    @tla.kernel
    def kernel(team: tla.Int32):
        with tla.vector():
            tla_dist.sync()
            tla_dist.sync("mte", team)
            tla_dist.sync_all("rdma")
            tla_dist.barrier(team)
            tla_dist.barrier("rdma", team)
            tla_dist.barrier_all()

    ir = kernel.dump_mlir(type_args=(tla.Int32(1),))
    for op, attr in (
        ("sync_all", ""),
        ("sync", "mte"),
        ("sync_all", "rdma"),
        ("barrier", ""),
        ("barrier", "rdma"),
        ("barrier_all", ""),
    ):
        assert any(
            line.strip().partition(" ")[0] == f"tla_dist.{op}"
            and (f'transport = "{attr}"' in line if attr else "transport" not in line)
            for line in ir.splitlines()
        )


def test_explicit_mte_barrier_rejected():
    @tla.kernel
    def kernel():
        with tla.vector():
            tla_dist.barrier_all("mte")

    with pytest.raises(TlaLoweringError, match="requires transport"):
        kernel.dump_mlir(type_args=())
