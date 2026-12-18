# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native communication ABI and file lowering regressions, requiring no NPU."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

MEMREF = "memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<gm>>"


def static_tensor_type(rank, padded=False):
    shape = "4" if rank == 1 else "4, 4"
    stride = ("2" if padded else "1") if rank == 1 else ("8, 1" if padded else "4, 1")
    coord = "0" if rank == 1 else "0, 0"
    return (
        f"!tla.tensor<!tla.layout<!tla.shape<{shape}>, !tla.stride<{stride}>, "
        f"!tla.shape<{shape}>, RowMajor>, !tla.coord<{coord}>, !tla.ptr<f16, gm, 4>>"
    )


class LaunchAbiTests(unittest.TestCase):
    def assert_abi_matches_catlass(self, types, *, require_abi=True):
        from catlass import _tla_type_bridge
        from catlass._mlir import ir
        from catlass.compiler_bridge import lower_tlair_module_to_mlir

        from catccos.tla_dist.compiler import _native_pipeline

        args = ", ".join(f"%arg{i}: {ty}" for i, ty in enumerate(types))
        arg_attrs = ", ".join("{tla.dynamic_gm}" if ty.startswith("memref") else "{}" for ty in types)
        signature = ", ".join(types)

        def module(sync_op):
            return f"""module {{
              "tla.func"() ({{
                ^bb0({args}):
                "tla.vector"() ({{ {sync_op} }}) : () -> ()
                tla.return
              }}) {{sym_name = "kernel", function_type = ({signature}) -> (), arg_attrs = [{arg_attrs}]}} : () -> ()
            }}"""

        with ir.Context() as context:
            context.allow_unregistered_dialects = True
            _tla_type_bridge.load_tla_dialect(context)
            pipeline = _native_pipeline()
            pipeline.load_dist_dialect(context)
            extension = pipeline.extension
            compute = ir.Module.parse(module("tla.pipe_barrier [#tla.pipe<all>]"))
            expected = lower_tlair_module_to_mlir(compute).kernel_abi
            fusion = ir.Module.parse(module('"tla_dist.barrier_all"() : () -> ()'))
            actual = lower_tlair_module_to_mlir(fusion, pipeline_extension=extension).kernel_abi
            if require_abi:
                self.assertIsNotNone(expected)
            self.assertEqual(actual, expected)

    def test_four_dynamic_tensors_and_rank_scalars(self):
        types = [MEMREF, "index", "index"] * 2
        types += [MEMREF.replace("f16", "f32"), "index", "index"] * 2
        self.assert_abi_matches_catlass(types + ["i32", "i32"])

    def test_mixed_pointers_and_scalars(self):
        pointer = "!tla.ptr<f32, gm, 16>"
        for types in (
            ["i32", pointer, MEMREF, "index", "index", "index"],
            [MEMREF, "index", "index", pointer, "i32"],
            [pointer, "i32"],
        ):
            with self.subTest(types=types):
                self.assert_abi_matches_catlass(types)

    def test_static_and_dynamic_tensors(self):
        dynamic = [MEMREF, "index", "index"]
        for rank in (1, 2):
            static = [static_tensor_type(rank)]
            for types in (static, static + dynamic, dynamic + static):
                with self.subTest(types=types):
                    self.assert_abi_matches_catlass(types + ["i32"])

    def test_padded_static_tensor(self):
        self.assert_abi_matches_catlass(
            [static_tensor_type(2), static_tensor_type(2, padded=True), "!tla.ptr<f32, gm, 16>", "i32"]
        )

    def test_column_major_static_tensor(self):
        tensor = static_tensor_type(2).replace("4, 1", "1, 4").replace("RowMajor", "ColumnMajor")
        self.assert_abi_matches_catlass([tensor])
        self.assert_abi_matches_catlass([tensor, MEMREF, "index", "index"])

    def test_tensor_descriptor_without_origin_companions(self):
        for rank in (1, 2):
            tensor = static_tensor_type(rank)
            dynamic = tensor.replace("!tla.shape<4", "!tla.shape<?", 1)
            for descriptor in (dynamic, static_tensor_type(rank, padded=True)):
                with self.subTest(descriptor=descriptor):
                    self.assert_abi_matches_catlass([tensor, descriptor, "i32"])

    def test_missing_or_invalid_origin_arguments(self):
        for suffix in ([], ["index"], ["index", "i32"], ["i64", "index"]):
            with self.subTest(suffix=suffix):
                self.assert_abi_matches_catlass([MEMREF] + suffix, require_abi=False)

    def test_other_memref_types(self):
        for ty in (
            MEMREF.replace("?x?x?x?x", "?x?x").replace("[?, ?, ?, ?]", "[?, ?]"),
            MEMREF.replace("<gm>", "<ub>"),
        ):
            with self.subTest(ty=ty):
                self.assert_abi_matches_catlass([ty, "index", "index"], require_abi=False)


def test_cli_uses_only_package_binary(tmp_path, monkeypatch):
    from catccos.tla_dist import compiler_bridge

    package = tmp_path / "catccos/tla_dist"
    external = tmp_path / "TlaDistCompile"
    external.touch(mode=0o755)
    monkeypatch.setenv("TLA_DIST_DSL_COMPILE", str(external))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(compiler_bridge, "__file__", str(package / "compiler_bridge.py"))
    assert compiler_bridge.resolve_tla_dist_compile() is None
    bundled = package / "bin/TlaDistCompile"
    bundled.parent.mkdir(parents=True)
    bundled.touch(mode=0o755)
    assert compiler_bridge.resolve_tla_dist_compile() == bundled


def test_cli_returns_lowered_ir_and_pass_dump(tmp_path, monkeypatch):
    from catccos.tla_dist import compiler_bridge

    output = tmp_path / "lowered.mlir"

    def run(command, **kwargs):
        assert "--mlir-print-ir-before-all" in command
        assert all("metadata" not in arg for arg in command)
        output.write_text("module {}")
        return SimpleNamespace(stderr="pass dump")

    monkeypatch.setattr(compiler_bridge, "resolve_tla_dist_compile", lambda: Path("/compiler"))
    monkeypatch.setattr(compiler_bridge.subprocess, "run", run)
    result = compiler_bridge.lower_tlair_to_mlir_cli(
        tlair_mlir="module {}", mlir_path=output, compile_option=SimpleNamespace(print_ir=True)
    )
    assert vars(result) == {"lowered_mlir": "module {}", "pass_ir_dump": "pass dump"}


def test_cli_rejects_stale_output(tmp_path, monkeypatch):
    from catccos.tla_dist import compiler_bridge

    output = tmp_path / "lowered.mlir"
    output.write_text("old lowered MLIR")
    monkeypatch.setattr(compiler_bridge, "resolve_tla_dist_compile", lambda: Path("/compiler"))
    monkeypatch.setattr(compiler_bridge.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stderr=""))

    with pytest.raises(compiler_bridge.TlaKernelCompileError, match="without producing lowered MLIR"):
        compiler_bridge.lower_tlair_to_mlir_cli(tlair_mlir="module {}", mlir_path=output)
