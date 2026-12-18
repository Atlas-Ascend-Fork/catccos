# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the SHMEM link inputs supplied by CATCCOS."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import bc_compile

from catccos import _bc_compile as shmem
from catccos._rdma import RdmaConfig
from catccos.tla_dist import compiler


@pytest.fixture
def backend_inputs(tmp_path, monkeypatch):
    directory = tmp_path / "bc"
    directory.mkdir()
    for mode in ("aiv", "mix_aiv"):
        (directory / f"shmem.{mode}.c310.bc").write_bytes(mode.encode())
    monkeypatch.setattr(bc_compile, "_resolve_config", lambda: SimpleNamespace(cce_arch="c310"))
    monkeypatch.setattr(shmem, "_inputs", lambda: tmp_path)
    monkeypatch.setattr(shmem, "_cache_dir", lambda cfg, inputs: directory)
    plugin = tmp_path / "pipeline.so"
    plugin.write_bytes(b"plugin")
    monkeypatch.setattr(compiler, "_native_pipeline", lambda: SimpleNamespace(__file__=str(plugin)))
    return plugin, directory


@pytest.mark.parametrize("mode,kind", [("aic", None), ("aiv", "aiv"), ("mix", "mix_aiv")])
def test_additional_bitcodes_by_kernel_mode(backend_inputs, mode, kind):
    _, directory = backend_inputs
    expected = () if kind is None else (directory / f"shmem.{kind}.c310.bc",)
    assert compiler._additional_bitcodes(mode) == expected


def test_missing_bitcode_fails_without_rebuilding(backend_inputs, monkeypatch):
    _, directory = backend_inputs
    (directory / "shmem.aiv.c310.bc").unlink()
    monkeypatch.setattr(shmem, "_build_if_missing", lambda cfg: pytest.fail("unexpected rebuild"))
    with pytest.raises(compiler.TlaRuntimeUnavailableError, match="Missing SHMEM bitcode.*import catccos"):
        compiler._additional_bitcodes("aiv")


def test_offline_build_uses_linked_headers_only_when_missing_from_package(tmp_path, monkeypatch):
    inputs = tmp_path / "bc_src"
    installed = tmp_path / "installed"
    monkeypatch.setattr(shmem, "_inputs", lambda: inputs)
    monkeypatch.setattr(shmem, "find_spec", lambda name: SimpleNamespace(origin=installed / "__init__.py"))
    with pytest.raises(RuntimeError, match="Install cann-shmem"):
        shmem._shmem_root.__wrapped__()
    for root in (inputs / "shmem", installed):
        for subdir in ("include", "src/device", "src/device_simt", "src/host_device"):
            (root / subdir).mkdir(parents=True)
        (root / "include/shmem.h").touch()
        assert shmem._shmem_root.__wrapped__() == root


def test_unavailable_toolchain_is_deferred_to_compile(monkeypatch):
    def unavailable():
        raise RuntimeError("missing ccec")

    monkeypatch.setattr(bc_compile, "_resolve_config", unavailable)
    assert shmem.autobuild_on_import() is None
    with pytest.raises(compiler.TlaRuntimeUnavailableError, match="missing ccec"):
        compiler._additional_bitcodes("aiv")


def test_prebuild_reports_subprocess_failure(monkeypatch, capsys):
    def fail(cfg):
        raise subprocess.SubprocessError("failed to link")

    monkeypatch.setattr(bc_compile, "_resolve_config", lambda: object())
    monkeypatch.setattr(shmem, "_build_if_missing", fail)
    assert shmem.autobuild_on_import() is None
    assert "SHMEM bitcode prebuild skipped: failed to link" in capsys.readouterr().err


def test_cache_fingerprint_tracks_catccos_artifacts(backend_inputs):
    plugin, directory = backend_inputs
    paths = (plugin, directory / "shmem.aiv.c310.bc", directory / "shmem.mix_aiv.c310.bc")
    before = compiler._fusion_cache_key("base")
    assert before != compiler._fusion_cache_key("different compute key")
    for path in paths:
        path.write_bytes(b"updated " + path.read_bytes())
        after = compiler._fusion_cache_key("base")
        assert after != before
        before = after


@pytest.mark.skipif(not os.getenv("ASCEND_HOME_PATH"), reason="requires the configured BC toolchain")
def test_shmem_cache_separates_backends_and_doorbell_modes():
    cfg = bc_compile._resolve_config()
    configs = (RdmaConfig("NONE"), RdmaConfig("XSCALE"), RdmaConfig("HNS_1825", 0), RdmaConfig("HNS_1825", 1))
    keys = {shmem._cache_key(cfg, shmem._inputs(), shmem._shmem_root(), config.compiler_flags()) for config in configs}
    assert len(keys) == len(configs)


@pytest.mark.skipif(not os.getenv("ASCEND_HOME_PATH"), reason="SHMEM import build needs CANN")
def test_first_import_builds_and_reuses_shmem_bitcode(tmp_path):
    # Reuse CATLASS's initialized compute templates, but start with no CATCCOS artifacts.
    root = tmp_path / "bc"
    root.mkdir()
    compute = bc_compile._ensure_cache(bc_compile._resolve_config())
    (root / compute.name).symlink_to(compute, target_is_directory=True)
    env = {**os.environ, "CATLASS_DSL_CACHE_DIR": str(tmp_path)}

    def start():
        return subprocess.Popen([sys.executable, "-c", "import catccos"], env=env)

    first, peer = start(), start()
    assert first.wait() == peer.wait() == 0
    outputs = sorted((root / "catccos").glob("*/*.bc"))
    assert [p.name for p in outputs] == ["shmem.aiv.c310.bc", "shmem.mix_aiv.c310.bc"]
    stamps = [p.stat().st_mtime_ns for p in outputs]
    assert start().wait() == 0
    assert stamps == [p.stat().st_mtime_ns for p in outputs]


def test_shmem_compile_preserves_rdma_and_mixed_vector_abi(tmp_path, monkeypatch):
    tools = bc_compile.BCToolchain(tmp_path / "ccec", tmp_path / "llvm-link", tmp_path)
    cfg = bc_compile.BCConfig(bc_compile.BCPaths(tmp_path, tmp_path, tmp_path), tools, "c310", 3510, tmp_path)
    rdma_flags = [
        "-DTLA_DIST_ENABLE_RDMA=1",
        "-DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1",
        "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=0",
    ]
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: commands.append(args))
    shmem._build(cfg, tmp_path, tmp_path, tmp_path, RdmaConfig("HNS_1825", 0).compiler_flags())

    compiled = []
    linked = []
    for args in commands:
        if str(args[0]) == str(tools.ccec):
            compiled.append(args)
            continue
        assert str(args[0]) == str(tools.llvm_link)
        mode = str(args[-1]).split("/")[-1].split(".")[1]
        linked.append(mode)
        assert len(compiled) == 5
        for command in compiled:
            assert set(rdma_flags).issubset(command)
            assert "--cce-aicore-arch=dav-c310-vec" in command
            assert ("-D__CCE_AICORE_ENABLE_MIX__=1" in command) == (mode == "mix_aiv")
            assert ("-DTLA_DIST_REQUIRE_MIX_SYNC" in command) == (mode == "mix_aiv")
            assert "-cce-enable-mix" not in command and "-enable-mix=true" not in command
        compiled.clear()
    assert linked == ["aiv", "mix_aiv"]
