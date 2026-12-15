# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the SHMEM helpers for the active CANN toolchain on first import."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from catlass import bc_compile

from ._rdma import _get_rdma_config

_MODES = ("aiv", "mix_aiv")
_MODULES = ("amo", "collective", "direct", "mem", "rma")


def _inputs() -> Path:
    package = Path(__file__).resolve().parent
    bundled = package / "tla_dist/bc_src"
    if bundled.is_dir():
        return bundled
    build = Path(os.environ.get("TLA_DIST_DSL_BUILD_DIR", package.parent / "csrc/mlir/build"))
    inputs = build / "python/catccos/tla_dist/bc_src"
    if not (inputs / "Vector").is_dir():
        raise RuntimeError("Run build.sh to prepare the CATCCOS bitcode sources.")
    return inputs


@lru_cache(maxsize=1)
def _shmem_root() -> Path:
    spec = find_spec("shmem")
    if spec and spec.origin:
        root = Path(spec.origin).resolve().parent
        if all((root / "src" / subdir).is_dir() for subdir in ("device", "device_simt", "host_device")):
            return root
    build = Path(os.environ.get("TLA_DIST_DSL_BUILD_DIR", Path(__file__).resolve().parents[1] / "csrc/mlir/build"))
    if (build / "shmem_headers/include/shmem.h").is_file():
        return (build / "shmem_headers").resolve()
    raise RuntimeError("Install cann-shmem with the device, device_simt and host_device headers.")


@lru_cache(maxsize=4)
def _cache_key(cfg: bc_compile.BCConfig, inputs: Path, shmem: Path, rdma_flags: tuple[str, ...]) -> str:
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update("\0".join(rdma_flags).encode())
    version = shmem / "version.info"
    if version.is_file():
        digest.update(version.read_bytes())
    for subdir in ("include", "src/device", "src/device_simt", "src/host_device"):
        for header in sorted((shmem / subdir).rglob("*.h*")):
            if header.suffix in (".h", ".hpp"):
                digest.update(str(header.relative_to(shmem)).encode() + b"\0")
                digest.update(hashlib.sha256(header.read_bytes()).digest())
    for tool in (cfg.toolchain.ccec, cfg.toolchain.llvm_link):
        digest.update(bc_compile._ccec_id(tool).encode())
    digest.update(str(cfg.toolchain.ascend_home.resolve()).encode())
    # Track device sources, generated inputs and selected direct and transitive headers.
    groups = (
        (
            inputs,
            (
                *(f"Vector/{name}.cpp" for name in _MODULES),
                "RemoteCopyTypes.inc",
                "include/catccos/comm/tile/tile_remote_copy.hpp",
                "include/catccos/comm/tile/copy_int4_rowmajor.hpp",
                "include/catccos/detail/remote_copy_type.hpp",
            ),
        ),
        (cfg.paths.bc_include, ("common.h", "dma_common.h")),
        (
            cfg.paths.catlass_include,
            ("catlass/arch/arch.hpp", "catlass/gemm/gemm_type.hpp", "catlass/layout/layout.hpp"),
        ),
    )
    for root, names in groups:
        for name in names:
            digest.update(name.encode() + b"\0")
            digest.update(hashlib.sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()[:24]


def _build(cfg: bc_compile.BCConfig, inputs: Path, tmp: Path, shmem: Path, rdma_flags: tuple[str, ...]) -> None:
    cann = cfg.toolchain.ascend_home
    tik = cann / "compiler/tikcpp"
    includes = (
        inputs,
        cann / "include",
        tik,
        tik / "tikcfw",
        tik / "tikcfw/impl",
        tik / "tikcfw/interface",
        cfg.paths.catlass_include,
        inputs / "include",
        cfg.paths.bc_include,
        shmem / "include",
        shmem / "src",
        shmem / "src/device",
        shmem / "src/device_simt",
    )
    flags = [
        "-O2",
        "-mllvm",
        "-disable-llvm-optzns",
        "-x",
        "cce",
        "--cce-auto-sync=off",
        "--cce-aicore-only",
        "--cce-generic-addrspace=off",
        "-emit-llvm",
        "-c",
        f"-DCATLASS_ARCH={cfg.catlass_arch}",
        *rdma_flags,
        "-DL2_CACHE_HINT",
        "-DTILING_KEY_VAR",
        "-Wno-ignored-attributes",
        *(f"-I{p}" for p in includes),
        "--cce-enable-print",
        f"--cce-aicore-arch=dav-{cfg.cce_arch}-vec",
        "-std=c++17",
    ]
    for mode in _MODES:
        # Select MIX synchronization in headers while keeping the plain C ABI exports.
        mix = ["-D__CCE_AICORE_ENABLE_MIX__=1", "-DTLA_DIST_REQUIRE_MIX_SYNC"] if mode == "mix_aiv" else []
        modules = []
        for name in _MODULES:
            output = tmp / f"{name}.bc"
            subprocess.run(
                [cfg.toolchain.ccec, *flags, *mix, inputs / "Vector" / f"{name}.cpp", "-o", output],
                check=True,
                stderr=subprocess.PIPE,
                text=True,
            )
            modules.append(output)
        bc_compile.link_bc(modules, tmp / f"shmem.{mode}.{cfg.cce_arch}.bc", cfg)


def _cache_dir(cfg: bc_compile.BCConfig, inputs: Path) -> Path:
    key = _cache_key(cfg, inputs, _shmem_root(), _get_rdma_config().compiler_flags())
    return (cfg.cache_dir / "catccos" / key).resolve()


def get_bitcode(kind: str) -> Path:
    """Look up the SHMEM template prepared at import time."""
    cfg = bc_compile._resolve_config()
    path = _cache_dir(cfg, _inputs()) / f"shmem.{kind}.{cfg.cce_arch}.bc"
    if not path.is_file():
        raise RuntimeError(
            f"Missing SHMEM bitcode: {path}. Check the CANN environment and run: python -c \"import catccos\""
        )
    return path


def _build_if_missing(cfg: bc_compile.BCConfig) -> Path:
    inputs = _inputs()
    cache = _cache_dir(cfg, inputs)
    outputs = [cache / f"shmem.{mode}.{cfg.cce_arch}.bc" for mode in _MODES]
    if all(p.is_file() for p in outputs):
        return cache
    # Use the same lock as CATLASS so a concurrent cache clean also waits.
    with bc_compile._cache_lock(cfg.cache_dir):
        if all(p.is_file() for p in outputs):
            return cache
        cache.mkdir(parents=True, exist_ok=True)
        print(f"catccos: building SHMEM bitcode in {cache}", file=sys.stderr)
        with TemporaryDirectory(dir=cache) as tmp:
            try:
                _build(cfg, inputs, Path(tmp), _shmem_root(), _get_rdma_config().compiler_flags())
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"SHMEM bitcode compilation failed: {exc}\n{exc.stderr or ''}") from exc
            for output in outputs:
                (Path(tmp) / output.name).replace(output)
    return cache


def autobuild_on_import() -> Path | None:
    """Skip unavailable toolchains and report expected prebuild failures."""
    try:
        cfg = bc_compile._resolve_config()
    except (OSError, RuntimeError):
        return None

    try:
        return _build_if_missing(cfg)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"catccos: SHMEM bitcode prebuild skipped: {exc}", file=sys.stderr)
        return None
