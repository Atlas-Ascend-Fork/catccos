# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile specialized kernels containing communication operations."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from catlass import execution
from catlass.base_dsl import BaseDSL
from catlass.base_dsl.compiler import bind_compile_call
from catlass._mlir import ir
from catlass.base_dsl.jit_executor import JitCompiledFunction
from catlass.execution import TlaKernelCompileError, TlaRuntimeUnavailableError

from .._bc_compile import get_bitcode
from .._rdma import _get_rdma_config


def _shmem_bitcode(kind: str) -> Path:
    try:
        return get_bitcode(kind)
    except (OSError, RuntimeError) as exc:
        raise TlaRuntimeUnavailableError(f"Cannot load CATCCOS SHMEM bitcode: {exc}") from exc


@lru_cache(maxsize=128)
def _file_digest(path, identity):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_file(path):
    stat = path.stat()
    return str(path), _file_digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns))


@lru_cache(maxsize=1)
def _native_pipeline():
    try:
        return importlib.import_module(f"{__package__}._pipeline")
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}._pipeline":
            raise
        # A source checkout stores the module beside the build-tree CLI.
        native_dir = Path(
            os.environ.get(
                "TLA_DIST_DSL_BUILD_DIR",
                Path(__file__).resolve().parents[2] / "csrc/mlir/build",
            )
        )
        modules = list((native_dir / "python/catccos/tla_dist").glob("_pipeline*.so"))
        if len(modules) != 1:
            raise
        spec = importlib.util.spec_from_file_location(f"{__package__}._pipeline", modules[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _pipeline_extension():
    return _native_pipeline().extension


def _has_communication(module: ir.Module) -> bool:
    has_communication = False

    def visit(op):
        nonlocal has_communication
        if op.name.startswith("tla_dist."):
            has_communication = True
            return ir.WalkResult.INTERRUPT
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return has_communication


def _additional_bitcodes(kernel_mode: str) -> tuple[Path, ...]:
    if kernel_mode == "aiv":
        return (_shmem_bitcode("aiv"),)
    if kernel_mode == "mix":
        return (_shmem_bitcode("mix_aiv"),)
    return ()


def _fusion_cache_key(compute_key: str) -> str:
    paths = (Path(_native_pipeline().__file__), _shmem_bitcode("aiv"), _shmem_bitcode("mix_aiv"))
    inputs = [_fingerprint_file(path) for path in paths]
    payload = {"catlass": compute_key, "communication_inputs": inputs}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def compile(func: Any, *args: Any, **kwargs: Any) -> JitCompiledFunction:
    """Compile a kernel whose specialized IR contains communication operations."""
    kernel, samples, options = bind_compile_call(func, args, kwargs)
    return _compile_fusion(kernel, samples, execution.compile_option_from_kwargs(options))


def _compile_fusion(kernel, samples, compile_option):
    """Fusion orchestration adapted from CATLASS _compile_kernel at 50965a2c."""
    lowered = BaseDSL()._lower(
        kernel.fn,
        kind=kernel.kind,
        options=dict(kernel.options),
        type_args=samples,
        location=kernel.decorator_location,
    )
    if not _has_communication(lowered.module):
        raise ValueError(
            "tla_dist.compile() requires a tla_dist operation in the specialized kernel. "
            "Use tla.compile() for pure compute kernels."
        )
    lowered.module.operation.attributes["tla_dist.rdma_backend"] = ir.StringAttr.get(
        _get_rdma_config().backend, context=lowered.module.context
    )
    extern_compile_specs = lowered.extern_compile_specs
    if compile_option.debug_info:
        # A source-only edit must invalidate a binary carrying the old line table.
        tlair_mlir = lowered.module.operation.get_asm(print_generic_op_form=True, enable_debug_info=True)
    else:
        tlair_mlir = lowered.asm(generic=True)
    entrypoint = lowered.entrypoint
    # Everything below needs CANN; the frontend IR does not, so flush it first.
    execution._write_early_tlair_dump(entrypoint, tlair_mlir)
    compiler_bridge_path = execution.resolve_bridge_extension_path()
    # Located, not required: the pass pipeline below runs without CANN, and the
    # device-code step raises for itself once the IR has been flushed.
    hivmc = execution._find_hivmc_a5()
    target = execution._resolve_kernel_target(compile_option)
    cache_dir = compile_option.cache_dir or execution._default_cache_dir()
    lowered_argument_trees = lowered.argument_trees
    original_signature = BaseDSL()._get_signature(kernel.fn)
    compute_key = execution._cache_key(
        tlair_mlir=tlair_mlir,
        entrypoint=entrypoint,
        compile_option=compile_option,
        compiler_bridge_path=compiler_bridge_path,
        hivmc=hivmc,
        target=target,
        extern_compile_specs=extern_compile_specs,
    )
    cache_key = _fusion_cache_key(compute_key)
    artifact_dir = cache_dir / cache_key
    manifest = artifact_dir / "manifest.json"

    can_reuse_cache = compile_option.cache_enabled and not compile_option.force_recompile
    current_extern_manifest = None
    # For kernels with tla.extern, check if current cache is valid, load it or recompile if not.
    if can_reuse_cache and extern_compile_specs:
        current_extern_manifest = execution._load_current_extern_cache_manifest(
            manifest,
            cache_key=cache_key,
            target_arch=target.target_arch,
            extern_compile_specs=extern_compile_specs,
        )
        can_reuse_cache = current_extern_manifest is not None

    # For all kernels, check the memory cache, and reuse it if valid.
    if can_reuse_cache:
        cached_memory = execution._get_memory_cached_function(cache_key)
        if cached_memory is not None:
            compiled = execution._new_jit_compiled_function_from_cached(
                cached_memory,
                argument_trees=lowered_argument_trees,
                original_signature=original_signature,
            )
            execution._set_memory_cached_function(compiled)
            execution._copy_kept_artifacts(compiled)
            return compiled

    # For kernels with tla.extern, reuse the above cache (or None);
    # For other kernels, load the manifest if it exists.
    if can_reuse_cache and manifest.exists():
        cached = current_extern_manifest if current_extern_manifest is not None else execution._load_manifest(manifest)
        kernel_binary_path = artifact_dir / str(cached["kernel_binary"])
        mlir_path = artifact_dir / str(cached["lowered_mlir"])
        cached_pass_dump = cached.get("pass_ir_dump")
        pass_dump_path = artifact_dir / str(cached_pass_dump) if cached_pass_dump else None
        static_metadata = execution._runtime_metadata_from_manifest(cached, entrypoint=entrypoint)
        if (
            static_metadata is not None
            and execution._cache_manifest_has_current_workspace_abis(cached)
            and kernel_binary_path.exists()
            and mlir_path.exists()
        ):
            lowered_llvm = mlir_path.read_text()
            expected_entrypoint = static_metadata.entrypoint
            cached_kernel_abi, cached_abi_packer = execution._prepared_kernel_abi_from_manifest(
                cached, expected_entrypoint=expected_entrypoint
            )
            compiled = execution._new_jit_compiled_function(
                cache_key=cache_key,
                cache_dir=artifact_dir,
                tlair_mlir=tlair_mlir,
                lowered_llvm=lowered_llvm,
                entrypoint=entrypoint,
                compiler_bridge_path=compiler_bridge_path,
                hivmc_path=hivmc,
                kernel_binary_path=kernel_binary_path,
                compile_option=execution._resolve_compile_option_from_metadata(
                    compile_option,
                    static_metadata,
                ),
                pass_ir_dump=pass_dump_path.read_text() if pass_dump_path and pass_dump_path.exists() else "",
                kernel_abi=cached_kernel_abi,
                abi_packer=cached_abi_packer,
                runtime_metadata=static_metadata,
                ub_static_bytes=int(cached.get("ub_static_bytes", 0)),
                ub_programmable_bytes=int(cached.get("ub_programmable_bytes", 0)),
                ub_dynamic_base=int(cached.get("ub_dynamic_base", -1)),
                argument_trees=lowered_argument_trees,
                original_signature=original_signature,
            )
            execution._set_memory_cached_function(compiled)
            execution._copy_kept_artifacts(compiled)
            return compiled

    artifact_dir.mkdir(parents=True, exist_ok=True)
    mlir_path = artifact_dir / "lowered.mlir"
    pass_dump_path = artifact_dir / "pass-ir-dump.mlir"
    kernel_binary_path = artifact_dir / "kernel.o"

    try:
        lowering_result = execution._run_typed_bridge_to_mlir(
            lowered_module=lowered.module,
            pipeline_extension=_pipeline_extension(),
            mlir_path=mlir_path,
            compile_option=compile_option,
        )
    except TlaKernelCompileError as exc:
        if exc.pass_ir_dump:
            execution._write_pass_ir_dump(pass_dump_path, exc.pass_ir_dump)
            execution._write_early_lowering_dump(entrypoint, None, exc.pass_ir_dump)
            raise TlaKernelCompileError(
                str(exc),
                diagnostics=exc.diagnostics,
                pass_ir_dump=exc.pass_ir_dump,
                compiler_output=exc.compiler_output,
                verbose_detail="\n".join(
                    detail
                    for detail in (
                        exc.verbose_detail,
                        f"pass IR dump: {pass_dump_path}",
                    )
                    if detail
                ),
                diagnostic_input_mlir=exc.diagnostic_input_mlir,
            ) from None
        raise
    if lowering_result.pass_ir_dump:
        execution._write_pass_ir_dump(pass_dump_path, lowering_result.pass_ir_dump)
    lowered_llvm = mlir_path.read_text()
    if not lowered_llvm.strip():
        raise TlaKernelCompileError("Compiler produced empty lowered MLIR.")
    # The pass pipeline is done and needed no CANN, so flush its IR before the
    # device-code step, which does. After the emptiness check, so a failed
    # lowering is reported as that rather than exported as an empty artifact.
    execution._write_early_lowering_dump(entrypoint, lowered_llvm, lowering_result.pass_ir_dump)
    static_metadata = lowering_result.runtime_metadata
    if static_metadata is None or static_metadata.entrypoint != entrypoint:
        raise TlaKernelCompileError(
            "Missing or inconsistent compiler-produced runtime metadata; rebuild the matching DSL."
        )
    resolved_option = execution._resolve_compile_option_from_metadata(
        compile_option,
        static_metadata,
    )
    kernel_abi = getattr(lowering_result, "kernel_abi", None)
    # Already accounts for a released reserve: the module is stamped before
    # lowering, so the pass and the host agree on one number.
    ub_programmable_bytes = lowering_result.ub_programmable_bytes
    expected_entrypoint = static_metadata.entrypoint
    abi_packer = execution._prepare_compiled_abi_packer(kernel_abi, expected_entrypoint=expected_entrypoint)
    # Everything above this point ran without CANN and has already exported its
    # IR. This is the first step that needs hivmc-a5, so it is where a missing
    # toolkit is reported.
    if hivmc is None:
        raise execution._hivmc_a5_not_found_error()
    variant = execution._select_bc_aggregate_variant(static_metadata)
    icache_cores = lowering_result.icache_prefetch_cores
    if icache_cores:
        bitcodes = execution._resolve_hivm_template_bitcode(resolved_option, variant=variant, icache_cores=icache_cores)
    else:
        bitcodes = execution._resolve_hivm_template_bitcode(resolved_option, variant=variant)
    helper_bitcode_files = bitcodes.split(",")
    hivmc_mlir_path, _ = execution._create_stamped_hivmc_input(
        mlir_path, lowered.module, static_metadata, bitcodes=bitcodes
    )
    user_bitcodes: list[Path] = []
    # Group dependencies by source content and compile target, because even if
    # the same source is compiled for multiple targets, the dependencies may differ.
    # For example:
    # {
    #     ("<source-sha256>", "aic.c310"): frozenset({Path("/path/to/aic.h")}),
    #     ("<source-sha256>", "aiv.c310"): frozenset({Path("/path/to/aiv.h")}),
    # }
    extern_dependency_groups: dict[tuple[str, str], frozenset[Path]] = {}
    for source_index, spec in enumerate(extern_compile_specs):
        _bitcodes, dependencies_by_target = execution._compile_ascendc_extern_source(
            spec.source,
            source_index=source_index,
            artifact_dir=artifact_dir,
            targets=execution._resolve_extern_targets(
                core_types=spec.core_types,
                target_arch=target.target_arch,
            ),
            user_include_dirs=spec.include_dirs,
        )
        user_bitcodes.extend(_bitcodes)
        source_sha256 = execution._extern_source_sha256(spec.source)
        for target_name, dependencies in dependencies_by_target.items():
            extern_dependency_groups[(source_sha256, target_name)] = dependencies
    helper_bitcode_files.extend(map(str, _additional_bitcodes(resolved_option.kernel_mode)))
    bitcodes = ",".join((*helper_bitcode_files, *map(str, user_bitcodes)))
    hivmc_input_mlir = hivmc_mlir_path.read_text()
    try:
        execution._run_checked(
            execution._build_hivmc_a5_command(
                compiler=hivmc,
                mlir_path=hivmc_mlir_path,
                kernel_binary_path=kernel_binary_path,
                compile_option=resolved_option,
                bitcodes=bitcodes,
            ),
            label="hivmc-a5",
            cwd=artifact_dir,
            diagnostic_input_mlir=hivmc_input_mlir,
        )
    finally:
        if hivmc_mlir_path != mlir_path:
            hivmc_mlir_path.unlink(missing_ok=True)
    if not kernel_binary_path.exists():
        raise TlaKernelCompileError(
            f"hivmc-a5 completed but output kernel artifact was not created at {kernel_binary_path}"
        )

    manifest_data = {
        "cache_key": cache_key,
        "debug_print_workspace_abi_revision": execution._DEBUG_PRINT_WORKSPACE_ABI_REVISION,
        "print_tensor_workspace_abi_revision": execution._PRINT_TENSOR_WORKSPACE_ABI_REVISION,
        "debug_tunnel_state_abi_revision": execution._DEBUG_TUNNEL_STATE_ABI_REVISION,
        "entrypoint": entrypoint,
        "kernel_binary": kernel_binary_path.name,
        "lowered_mlir": mlir_path.name,
        "pass_ir_dump": pass_dump_path.name if lowering_result.pass_ir_dump else None,
        "compiler_bridge": (str(compiler_bridge_path) if compiler_bridge_path else None),
        "hivmc": str(hivmc),
        # Historical compile inputs for inspection, not cache validity checks.
        "bc_aggregate_variant": variant,
        "helper_bitcode_files": helper_bitcode_files,
        "arch_scope": resolved_option.arch_scope,
        "kernel_abi": execution.kernel_abi_to_dict(kernel_abi),
        "runtime_metadata": static_metadata.to_dict(),
        # Read back on a cache hit, where lowering never runs to produce them.
        "ub_static_bytes": lowering_result.ub_static_bytes,
        "ub_programmable_bytes": ub_programmable_bytes,
        "ub_dynamic_base": lowering_result.ub_dynamic_base,
    }
    if extern_compile_specs:
        _, builtin_include_roots = execution._ascendc_compiler_inputs()
        manifest_data["extern_dependency_groups"] = execution._snapshot_extern_dependency_groups(
            extern_dependency_groups,
            builtin_include_roots=builtin_include_roots,
        )
    manifest.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n")
    compiled = execution._new_jit_compiled_function(
        cache_key=cache_key,
        cache_dir=artifact_dir,
        tlair_mlir=tlair_mlir,
        lowered_llvm=lowered_llvm,
        entrypoint=entrypoint,
        compiler_bridge_path=compiler_bridge_path,
        hivmc_path=hivmc,
        kernel_binary_path=kernel_binary_path,
        pass_ir_dump=lowering_result.pass_ir_dump,
        compile_option=resolved_option,
        kernel_abi=kernel_abi,
        abi_packer=abi_packer,
        runtime_metadata=static_metadata,
        ub_static_bytes=lowering_result.ub_static_bytes,
        ub_programmable_bytes=ub_programmable_bytes,
        ub_dynamic_base=lowering_result.ub_dynamic_base,
        argument_trees=lowered_argument_trees,
        original_signature=original_signature,
    )
    if compile_option.cache_enabled:
        execution._set_memory_cached_function(compiled)
    execution._copy_kept_artifacts(compiled)
    return compiled


__all__ = ["compile"]
