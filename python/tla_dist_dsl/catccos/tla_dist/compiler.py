# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Patchless CATCCOS compiler entry layered over ``catlass.execution``."""

from __future__ import annotations

import hashlib
import inspect
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import catlass.execution as _execution
from catlass.base_dsl.jit_executor import JitCompiledFunction
from catlass.dsl import TlaJitFunction, _bind_kernel_call_args
from catlass.execution import TlaRuntimeUnavailableError, TlaUnsupportedAbiError

from ._sync_metadata import (
    METADATA_ABI,
    PROTOCOL_ABI,
    STATE_ABI,
    SINGLE_MIX_AIV,
    PAIRED_MTE,
    SYNC_MODES,
    parse_runtime_metadata,
)
from ._shmem_contract import RESOURCE_ABI
from .compiler_bridge import bridge_path, build_kernel_abi, lower_tlair_to_mlir_cli

_COMPILE_LOCK = threading.RLock()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _runtime_options_from_kwargs(kwargs: dict[str, Any]) -> Any:
    """Preserve CATCCOS's explicit compile controls on Catlass."""
    runtime = _execution.compile_option_from_kwargs(kwargs)
    updates: dict[str, Any] = {}
    if "cache" in kwargs:
        updates["cache_enabled"] = bool(kwargs["cache"])
    if "cache_dir" in kwargs and kwargs["cache_dir"] is not None:
        updates["cache_dir"] = Path(kwargs["cache_dir"]).expanduser().resolve()
    if "force_recompile" in kwargs:
        updates["force_recompile"] = bool(kwargs["force_recompile"])
    if "arch_scope" in kwargs:
        arch_scope = str(kwargs["arch_scope"]).lower()
        updates["arch_scope"] = arch_scope
        updates["kernel_mode"] = "aic" if arch_scope.startswith("aic") else "aiv"
    if any(
        bool(kwargs.get(name))
        for name in (
            "mlir_print_ir_before",
            "mlir_print_ir_after",
            "mlir_print_ir_before_all",
            "mlir_print_ir_after_all",
        )
    ):
        updates["print_ir"] = True
    return replace(runtime, **updates) if updates else runtime


def _find_base_template(kind: str, *, icache: bool) -> Path | None:
    suffix = ".icache" if icache else ""
    name = f"meta_op.{kind}{suffix}.c310.bc"
    build_dir = _project_root() / "csrc" / "mlir" / "build"
    candidates = [
        Path(__file__).resolve().parent / "bc" / name,
        build_dir / "python" / "catccos" / "tla_dist" / "bc" / name,
    ]
    if kind == "aic":
        candidates.extend((build_dir / "bc" / "base" / name, build_dir / "tla" / "bc" / name))
    else:
        candidates.append(build_dir / "bc" / f"meta_op.tla_dist.{kind}{suffix}.c310.bc")
    return next((path.resolve() for path in candidates if path.is_file()), None)


def _resolve_base_bitcode(runtime: Any, *, icache_cores: frozenset[str] = frozenset()) -> str:
    """Resolve TLA_DIST templates with SHMEM already linked into the AIV image."""
    explicit = os.getenv("TLA_DIST_DSL_BASE_BITCODE")
    if explicit:
        paths = [Path(item).expanduser().resolve() for item in explicit.split(",")]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise TlaRuntimeUnavailableError(
                "TLA_DIST_DSL_BASE_BITCODE contains missing files: " + ", ".join(str(path) for path in missing)
            )
        return ",".join(str(path) for path in paths)

    if runtime.kernel_mode == SINGLE_MIX_AIV:
        kinds = ("mix_aiv",)
    elif runtime.kernel_mode == "mix" or runtime.kernel_mode in PAIRED_MTE:
        kinds = ("aic", "mix_aiv")
    else:
        kinds = ("aic",) if str(runtime.arch_scope).startswith("aic") else ("aiv",)
    paths = []
    for kind in kinds:
        icache = kind.removeprefix("mix_") in icache_cores
        path = _find_base_template(kind, icache=icache)
        if path is None:
            name = f"meta_op.{kind}{'.icache' if icache else ''}.c310.bc"
            raise TlaRuntimeUnavailableError(
                f"Required TLA_DIST template {name} was not found. "
                "Run python/tla_dist_dsl/build.sh or set TLA_DIST_DSL_BASE_BITCODE."
            )
        paths.append(str(path))
    return ",".join(paths)


def _bitcode_fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _catccos_execution_hooks() -> Iterator[None]:
    original_lower_driver = _execution._run_tla_lowering_to_mlir
    original_bridge_path = _execution.resolve_bridge_extension_path
    original_bitcode = _execution._resolve_hivm_template_bitcode
    original_hivmc_input = _execution._create_stamped_hivmc_input
    original_cache_key = _execution._cache_key
    original_resolve_metadata = _execution._resolve_compile_option_from_metadata
    original_manifest_metadata = _execution._runtime_metadata_from_manifest
    original_hivmc_command = _execution._build_hivmc_a5_command
    original_maker = _execution._new_jit_compiled_function

    def make_compiled(**kwargs):
        metadata = kwargs["runtime_metadata"]
        artifact = original_maker(**kwargs)
        if getattr(metadata, "sync_state_abi", 0):
            from dataclasses import fields
            from ._sync_runtime import SyncExecutionArgs
            from catlass.base_dsl.jit_executor import ExecutionArgs

            original_args = artifact.execution_args
            if not isinstance(original_args, SyncExecutionArgs):
                values = {}
                for field in fields(ExecutionArgs):
                    if field.init:
                        values[field.name] = getattr(original_args, field.name)
                binder = SyncExecutionArgs(
                    **values,
                    sync_state_abi=metadata.sync_state_abi,
                    sync_state_tail_bytes=metadata.sync_state_tail_bytes,
                )
                artifact.jit_module = replace(artifact.jit_module, execution_args=binder)
        return artifact

    def hivmc_command(**kwargs: Any) -> Any:
        runtime = kwargs["compile_option"]
        if runtime.kernel_mode in PAIRED_MTE:
            kwargs["compile_option"] = replace(runtime, kernel_mode="mix")
        return original_hivmc_command(**kwargs)

    def resolve_metadata(runtime: Any, metadata: Any) -> Any:
        if metadata.kernel_mode in SYNC_MODES:
            metadata.validate()
            resolved = original_resolve_metadata(
                runtime, replace(metadata, kernel_mode="mix" if metadata.kernel_mode in PAIRED_MTE else "aiv")
            )
            return replace(resolved, kernel_mode=metadata.kernel_mode)
        return original_resolve_metadata(runtime, metadata)

    def manifest_metadata(manifest: Any, *, entrypoint: str) -> Any:
        data = manifest.get("runtime_metadata")
        if isinstance(data, dict) and (data.get("kernel_mode") in SYNC_MODES or "sync_state_abi" in data):
            try:
                result = parse_runtime_metadata(data)
                return result if result.entrypoint == entrypoint else None
            except (TypeError, ValueError, KeyError):
                return None
        return original_manifest_metadata(manifest, entrypoint=entrypoint)

    def lower_driver(
        *,
        lowered_module: Any | None,
        tlair_mlir: str,
        mlir_path: Path,
        compile_option: Any | None = None,
    ) -> Any:
        """Use the live module; ``tlair_mlir`` is retained for Catlass hook compatibility."""
        if lowered_module is None:
            raise ValueError("TLA_DIST lowering requires a live MLIR module.")
        _execution._mark_ub_reserve_released(lowered_module, compile_option)
        # Keep the Python-owned MLIR module out of the TLA_DIST compiler process;
        # textual TLAIR is the complete subprocess boundary.
        module_ir = lowered_module.operation.get_asm(print_generic_op_form=True, enable_debug_info=True)
        return lower_tlair_to_mlir_cli(
            tlair_mlir=module_ir,
            kernel_abi=build_kernel_abi(lowered_module),
            mlir_path=mlir_path,
            compile_option=compile_option,
        )

    def resolve_bitcode(runtime: Any, *, variant: str = "normal", icache_cores: frozenset[str] = frozenset()) -> str:
        if variant != "normal" and not os.getenv("TLA_DIST_DSL_BASE_BITCODE"):
            raise TlaRuntimeUnavailableError(
                f"TLA_DIST bitcode variant {variant!r} is not built. "
                "Device print/debug helpers require compatible bitcode supplied "
                "through TLA_DIST_DSL_BASE_BITCODE."
            )
        return _resolve_base_bitcode(runtime, icache_cores=icache_cores)

    def hivmc_input(mlir_path: Path, module: Any, metadata: Any, *, bitcodes: str) -> tuple[Path, None]:
        # TlaDistCompile lowered the file in another process. The live Python
        # module still contains TLAIR. HIVMC receives the selected templates
        # through --link-aicore-bitcode alongside the lowered file.
        return mlir_path, None

    def cache_key(**kwargs: Any) -> str:
        runtime = kwargs["compile_option"]
        needs_sync = any(
            name in kwargs["tlair_mlir"]
            for name in ('"tla_dist.sync_all"', '"tla_dist.barrier_all"', '"tla_dist.signal"', '"tla_dist.wait_until"')
        )
        if (needs_sync or '"tla.arch.icache_prefetch"' in kwargs["tlair_mlir"]) and not os.getenv(
            "TLA_DIST_DSL_BASE_BITCODE"
        ):
            # The final core assignment is known only after lowering. A MIX
            # kernel can link normal bitcode on one core and icache on the other.
            templates = []
            for kind in ("aic", "aiv", "mix_aiv"):
                for icache in (False, True):
                    path = _find_base_template(kind, icache=icache)
                    if path is not None:
                        templates.append(path)
        else:
            # An initial AIC target can become MIX after splitting.
            template_runtime = replace(runtime, kernel_mode="mix") if runtime.kernel_mode == "aic" else runtime
            templates = [Path(value) for value in _resolve_base_bitcode(template_runtime).split(",")]
        kwargs["tlair_mlir"] = (
            f"{kwargs['tlair_mlir']}\n// tla_dist-template-bitcode-sha256: {_bitcode_fingerprint(templates)}\n"
            f"// tla_dist-signal-resource-abi: {RESOURCE_ABI}\n// single-mix-metadata-abi: {METADATA_ABI}"
            f"\n// sync-state-abi: {STATE_ABI} protocol: {PROTOCOL_ABI}"
        )
        return original_cache_key(**kwargs)

    _execution._new_jit_compiled_function = make_compiled
    _execution._run_tla_lowering_to_mlir = lower_driver
    _execution.resolve_bridge_extension_path = bridge_path
    _execution._resolve_hivm_template_bitcode = resolve_bitcode
    _execution._create_stamped_hivmc_input = hivmc_input
    _execution._build_hivmc_a5_command = hivmc_command
    _execution._cache_key = cache_key
    _execution._resolve_compile_option_from_metadata = resolve_metadata
    _execution._runtime_metadata_from_manifest = manifest_metadata
    try:
        yield
    finally:
        _execution._new_jit_compiled_function = original_maker
        _execution._run_tla_lowering_to_mlir = original_lower_driver
        _execution.resolve_bridge_extension_path = original_bridge_path
        _execution._resolve_hivm_template_bitcode = original_bitcode
        _execution._create_stamped_hivmc_input = original_hivmc_input
        _execution._build_hivmc_a5_command = original_hivmc_command
        _execution._cache_key = original_cache_key
        _execution._resolve_compile_option_from_metadata = original_resolve_metadata
        _execution._runtime_metadata_from_manifest = original_manifest_metadata


class CompileCallable:
    """Compile a kernel using either call arguments or explicit ``type_args``."""

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> JitCompiledFunction:
        if func is None:
            raise TlaUnsupportedAbiError("Function is not set or invalid.")
        if not isinstance(func, TlaJitFunction):
            raise TlaUnsupportedAbiError("tla_dist.compile expects a @tla.kernel or @tla_dist.kernel function.")

        type_args = kwargs.pop("type_args", None)
        if type_args is None:
            samples, kwargs = _bind_kernel_call_args(func.fn, args, kwargs)
            type_args = samples if samples else None
        elif args or kwargs.keys() & inspect.signature(func.fn).parameters.keys():
            raise TypeError("type_args cannot be combined with positional or keyword kernel arguments.")
        runtime = _runtime_options_from_kwargs(kwargs)
        with _COMPILE_LOCK, _catccos_execution_hooks():
            artifact = _execution.compile_and_cache(
                func.fn,
                kind=func.kind,
                options=func.options,
                compile_option=runtime,
                type_args=type_args,
                decorator_location=func.decorator_location,
            )
        from ._sync_runtime import install

        install()
        return artifact


compile = CompileCallable()

__all__ = ["CompileCallable", "compile"]
