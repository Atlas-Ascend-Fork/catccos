# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile CATCCOS kernels through TlaDistCompile and the device linker."""

# ruff: noqa: E402
import json
from pathlib import Path

import catccos  # noqa: F401
import pytest

pytest.importorskip("catlass._mlir.ir")
from catccos import tla_dist
from catccos.tla_dist.compiler import _execution
from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile
from catlass import tla

pytestmark = pytest.mark.skipif(
    resolve_tla_dist_compile() is None or _execution._find_hivmc_a5() is None,
    reason="build the DSL compiler and configure CANN to check device linkage",
)


@tla.kernel
def _profile():
    with tla.vector():
        tla.prof_start()
        tla.pipe_barrier(tla.pipes.ALL)
        tla.prof_end()


def test_profiling_lowers_to_control_register(tmp_path):
    artifact = tla_dist.compile(_profile, cache_dir=tmp_path)
    assert artifact.kernel_binary_path.is_file()
    ir = (artifact.kernel_binary_path.parent / "lowered.mlir").read_text()
    start = ir.index("hivm.hir.set_ctrl true at ctrl[0]")
    end = ir.index("hivm.hir.set_ctrl false at ctrl[0]", start)
    assert "hivm.hir.pipe_barrier[<PIPE_ALL>]" in ir[start:end]


@tla.kernel
def _prefetch(cube: tla.Constexpr, vector: tla.Constexpr):
    if cube is not None:
        with tla.cube():
            if cube:
                tla.arch.icache_prefetch(2)
            else:
                tla.pipe_barrier(tla.pipes.ALL)
    if vector is not None:
        with tla.vector():
            if vector:
                tla.arch.icache_prefetch(2)
            else:
                _ = tla.arch.get_icache_prefetch_status()
            tla_dist.sync_all(tla_dist.params.SyncTransport.MTE)


@pytest.mark.parametrize(
    ("cube", "vector", "templates"),
    [
        (None, True, ("aiv.icache",)),
        (None, False, ("aiv",)),
        (True, None, ("aic.icache",)),
        (True, False, ("aic.icache", "mix_aiv")),
        (False, True, ("aic", "mix_aiv.icache")),
        (True, True, ("aic.icache", "mix_aiv.icache")),
    ],
)
def test_prefetch_links_per_issuing_core(tmp_path, cube, vector, templates):
    artifact = tla_dist.compile(_prefetch, cube, vector, cache_dir=tmp_path)
    assert artifact.kernel_binary_path.is_file()
    manifest = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())
    assert [Path(p).name for p in manifest["helper_bitcode_files"]] == [f"meta_op.{t}.c310.bc" for t in templates]
