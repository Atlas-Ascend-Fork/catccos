# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_python_sources_parse() -> None:
    for source in list((ROOT / "catccos").rglob("*.py")) + list((ROOT / "examples").rglob("*.py")):
        ast.parse(source.read_text(encoding="utf-8"), filename=str(source))


def test_example_preserves_torch_owned_acl_lifecycle() -> None:
    source = _text("examples/fusion_ops/matmul_reduce_scatter.py")
    cleanup = source[source.index("    finally:", source.index("def run(")) :]
    assert "\n        tla.initialize(" not in source
    assert cleanup.index("shmem.aclshmem_finalize()") < cleanup.index("dist.destroy_process_group()")


def test_top_level_build_is_opt_in() -> None:
    top_level = (ROOT.parents[1] / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "option(CATCCOS_ENABLE_TLA_DIST_DSL" in top_level
    assert "if(CATCCOS_ENABLE_TLA_DIST_DSL)" in top_level


def test_import_uses_environment_catlass_even_with_populated_submodule(tmp_path) -> None:
    package = tmp_path / "python/tla_dist_dsl/catccos"
    pinned = tmp_path / "3rdparty/catlass/python/tla_dsl/catlass"
    installed = tmp_path / "site-packages/catlass"
    for directory in (package, pinned, installed):
        directory.mkdir(parents=True)
    (package / "__init__.py").write_text(_text("catccos/__init__.py"))
    (pinned / "__init__.py").write_text('raise AssertionError("unexpected submodule import")')
    (installed / "__init__.py").touch()
    script = f"""
import sys
sys.path.extend([{str(package.parent)!r}, {str(installed.parent)!r}])
before = sys.path.copy(), sys.meta_path.copy()
import catccos
assert (sys.path, sys.meta_path) == before
assert "catlass" not in sys.modules
import catlass
assert catlass.__file__ == {str(installed / "__init__.py")!r}
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        env={k: v for k, v in os.environ.items() if k != "ASCEND_HOME_PATH"},
        check=True,
    )


def test_namespace_import_survives_unavailable_catlass() -> None:
    script = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
sys.modules["catlass"] = None
import catccos
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script],
        env={**os.environ, "ASCEND_HOME_PATH": "/missing/cann"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SHMEM bitcode prebuild skipped" in result.stderr


def test_pipeline_plugin_uses_catlass_native_runtime() -> None:
    cmake = _text("csrc/mlir/lib/Tools/CMakeLists.txt")
    plugin = cmake[cmake.index("Python3_add_library(_pipeline") :]
    assert "CatlassAggregateCAPI" in plugin
    assert "_tla_type_bridge_native" not in plugin


def test_catlass_build_environment() -> None:
    root_cmake = _text("csrc/mlir/CMakeLists.txt")
    build = _text("build.sh")

    assert "CATLASS_DSL_PREBUILT_ASCENDNPU_IR" in root_cmake
    assert "set(ENV{CATLASS_DSL_ASCENDNPU_IR_ROOT}" in root_cmake
    assert "CATLASS_DSL_PREBUILT_ASCENDNPU_IR" in build
