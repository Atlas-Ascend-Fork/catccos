# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run with python -I in a clean environment containing the combined wheel and CANN."""

import os
import subprocess
import sys
from importlib import import_module
from importlib.metadata import distribution, packages_distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def run_import_orders():
    with TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CATLASS_", "TLA_DIST_DSL_"))}
        env.update(HOME=tmp, XDG_CACHE_HOME=tmp)
        for first in ("catlass", "catccos"):
            subprocess.run([sys.executable, "-I", __file__, first], cwd=tmp, env=env, check=True)
            env.update(TLA_DIST_DSL_BUILD_DIR="/missing/build", TLA_DIST_DSL_COMPILE="/missing/cli")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_import_orders()
        sys.exit(0)

    import_module("catccos" if sys.argv[1] == "catccos" else "catlass")

    import catlass
    import shmem
    from catlass import tla

    import catccos
    from catccos import _bc_compile, tla_dist
    from catccos.tla_dist import compiler, compiler_bridge

    owners = packages_distributions()
    assert len(owners["catccos"]) == 1 and owners["catccos"] == owners["catlass"], (
        "The same wheel must provide catccos and catlass"
    )
    combined = distribution(owners["catccos"][0])
    for module in (catccos, catlass):
        assert Path(module.__file__).resolve().parent == combined.locate_file(module.__name__).resolve()
    assert Path(shmem.__file__).resolve().parent == distribution("cann-shmem").locate_file("shmem").resolve()

    root = Path(tla_dist.__file__).parent
    assert Path(compiler._native_pipeline().__file__).resolve().parent == root
    assert _bc_compile._inputs().resolve() == root / "bc_src"
    assert not (root / "bc_src/shmem").exists()
    assert _bc_compile._shmem_root() == distribution("cann-shmem").locate_file("shmem")
    for kind in ("aiv", "mix_aiv"):
        assert _bc_compile.get_bitcode(kind).is_file()

    cli = compiler_bridge.resolve_tla_dist_compile()
    assert cli is not None and cli.resolve() == root / "bin/TlaDistCompile"
    subprocess.run([cli, "--print-pipeline=mlir"], stdout=subprocess.DEVNULL, check=True)

    @tla.kernel
    def barrier(mixed: tla.Constexpr):
        if mixed:
            with tla.cube():
                tla.pipe_barrier(tla.pipes.ALL)
        with tla.vector():
            tla_dist.barrier_all()

    with patch.object(compiler_bridge, "resolve_tla_dist_compile", return_value=None):
        for mixed in (False, True):
            assert tla_dist.compile(barrier, mixed).kernel_binary_path.is_file()
