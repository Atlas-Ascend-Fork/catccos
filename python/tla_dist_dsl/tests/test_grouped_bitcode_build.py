# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise production CMake dependencies with synthetic tools, never SDK codegen."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_grouped_bitcode_header_changes_reach_all_packaged_templates(tmp_path):
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    if cmake is None or ninja is None:
        pytest.skip("CMake and Ninja are needed for the CPU build-graph regression")
    dsl = tmp_path / "dsl"
    source = dsl / "csrc/mlir/bc"
    shutil.copytree(ROOT / "csrc/mlir/bc", source)
    (dsl / "catccos/tla_dist").mkdir(parents=True)
    shutil.copyfile(ROOT / "catccos/tla_dist/_shmem_contract.json", dsl / "catccos/tla_dist/_shmem_contract.json")
    tools = dsl / "tools"
    tools.mkdir()
    (tools / "build_base_bitcode.py").write_text(
        "import pathlib,sys\n"
        "out=pathlib.Path(sys.argv[sys.argv.index('--output-dir')+1]);out.mkdir(parents=True,exist_ok=True)\n"
        "for core in ('aic','aiv'):\n"
        " for suffix in ('','.icache'):\n"
        "  (out/f'meta_op.{core}{suffix}.c310.bc').write_text(core+suffix+'\\n')\n"
    )
    compiler = tmp_path / "bin"
    compiler.mkdir()
    fake_compile = """import hashlib,json,pathlib,sys
args=sys.argv[1:];out=pathlib.Path(args[args.index('-o')+1])
source=next(pathlib.Path(a) for a in args if a.endswith('.cpp'))
headers=[source.parent/'sync_common.h',source.parent/'sync_policy.h']
digest=hashlib.sha256(source.read_bytes()+b''.join(h.read_bytes() for h in headers)).hexdigest()
out.write_text(json.dumps({'source':source.name,'mix':'-DTLA_DIST_REQUIRE_MIX_SYNC' in args,'digest':digest})+'\\n')
"""
    fake_link = """import pathlib,sys
args=sys.argv[1:];index=args.index('-o');output=pathlib.Path(args[index+1])
output.write_bytes(b''.join(pathlib.Path(a).read_bytes() for a in args[:index]))
"""
    for name, body in (("ccec", fake_compile), ("llvm-link", fake_link)):
        tool = compiler / name
        tool.write_text(f"#!{sys.executable}\n" + body)
        tool.chmod(0o755)
    project = tmp_path / "CMakeLists.txt"
    project.write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(GroupedGraph NONE)\n"
        f'set(Python3_EXECUTABLE "{sys.executable}")\n'
        f'set(BISHENG_COMPILER_PATH "{compiler}")\n'
        f'set(TLA_DIST_DSL_ROOT "{dsl}")\n'
        f'set(CATCCOS_ROOT "{ROOT.parents[1]}")\n'
        f'set(CATLASS_TLA_DSL_ROOT "{ROOT.parents[1] / "3rdparty/catlass/python/tla_dsl"}")\n'
        f'set(TLA_DIST_CATLASS_INCLUDE_DIR "{ROOT.parents[1] / "3rdparty/catlass/include"}")\n'
        f'set(TLA_DIST_DSL_SHMEM_ROOT "{ROOT.parents[1] / "3rdparty/shmem"}")\n'
        f'set(TLA_DIST_PYTHON_OUTPUT_DIR "{tmp_path / "package"}")\n'
        "set(BISHENGIR_BUILD_TEMPLATE ON)\nset(ASCEND_HOME_PATH /synthetic-sdk)\n"
        "set(TLA_DIST_ENABLE_RDMA 0)\nadd_subdirectory(dsl/csrc/mlir/bc)\n"
    )
    build = tmp_path / "build"

    def run(*args):
        result = subprocess.run([cmake, *map(str, args)], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr

    run("-S", tmp_path, "-B", build, "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}")

    def packaged():
        run("--build", build, "--target", "tla_dist_shmem_bitcode")
        snapshots = []
        for kind, mix in (("aiv", False), ("mix_aiv", True)):
            for suffix in ("", ".icache"):
                path = tmp_path / "package/bc" / f"meta_op.{kind}{suffix}.c310.bc"
                linked = build / "dsl/csrc/mlir/bc" / f"meta_op.tla_dist.{kind}{suffix}.c310.bc"
                assert path.read_bytes() == linked.read_bytes()
                lines = path.read_text().splitlines()
                modules = [json.loads(line) for line in lines[1:]]
                assert [item["source"] for item in modules] == [
                    f"{name}.cpp" for name in ("amo", "collective", "direct", "mem", "rma")
                ]
                assert all(item["mix"] is mix for item in modules)
                snapshots.append(path.read_bytes())
        return snapshots

    previous = packaged()
    for header in ("sync_common.h", "sync_policy.h"):
        path = source / "Vector" / header
        path.write_text(path.read_text() + f"\n// Build-graph mutation of {header}.\n")
        current = packaged()
        assert all(before != after for before, after in zip(previous, current))
        previous = current
