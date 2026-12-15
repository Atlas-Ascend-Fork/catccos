# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""File-based communication lowering with TlaDistCompile."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from catlass.execution import TlaKernelCompileError, TlaRuntimeUnavailableError

from .._rdma import _get_rdma_config


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_tla_dist_compile() -> Path | None:
    """Locate the TLA_DIST command-line compiler without requiring an env script."""
    candidates: list[Path] = []
    explicit = os.getenv("TLA_DIST_DSL_COMPILE")
    if explicit:
        candidates.append(Path(explicit).expanduser())

    package_dir = Path(__file__).resolve().parent
    project_root = _project_root()
    candidates.extend(
        (
            package_dir / "bin" / "TlaDistCompile",
            project_root / "csrc" / "mlir" / "build" / "python" / "catccos" / "tla_dist" / "bin" / "TlaDistCompile",
            project_root / "csrc" / "mlir" / "build" / "tools" / "tla_dist-compile" / "TlaDistCompile",
        )
    )
    which = shutil.which("TlaDistCompile")
    if which:
        candidates.append(Path(which))

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    return None


@dataclass(frozen=True)
class FileLoweringResult:
    lowered_mlir: str
    pass_ir_dump: str


def lower_tlair_to_mlir_cli(
    *,
    tlair_mlir: str,
    mlir_path: Path,
    compile_option: Any | None = None,
) -> FileLoweringResult:
    """Lower TLAIR with ``TlaDistCompile`` to a file."""
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        raise TlaRuntimeUnavailableError(
            "TlaDistCompile was not found. Run python/tla_dist_dsl/build.sh or set "
            "TLA_DIST_DSL_COMPILE to the TlaDistCompile executable."
        )

    input_path = mlir_path.with_suffix(".tlair.mlir")
    input_path.write_text(tlair_mlir, encoding="utf-8")
    command = [
        str(compiler),
        str(input_path),
        f"--rdma-backend={_get_rdma_config().backend}",
        "--emit=mlir",
        "-o",
        str(mlir_path),
    ]
    print_requested = bool(compile_option is not None and compile_option.print_ir)
    if print_requested:
        command.append("--mlir-print-ir-before-all")
        command.append("--mlir-print-ir-after-all")

    mlir_path.unlink(missing_ok=True)
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr or ""
        raise TlaKernelCompileError(
            f"TlaDistCompile failed with exit code {exc.returncode}\n"
            f"cmd: {' '.join(command)}\n"
            f"stdout:\n{exc.stdout or ''}\n"
            f"stderr:\n{'<captured in pass IR dump>' if print_requested else stderr}",
            pass_ir_dump=stderr if print_requested else "",
        ) from exc

    if not mlir_path.is_file():
        raise TlaKernelCompileError(f"TlaDistCompile completed without producing lowered MLIR at {mlir_path}")
    lowered_mlir = mlir_path.read_text(encoding="utf-8")
    return FileLoweringResult(lowered_mlir, completed.stderr if print_requested else "")


__all__ = [
    "lower_tlair_to_mlir_cli",
    "resolve_tla_dist_compile",
]
