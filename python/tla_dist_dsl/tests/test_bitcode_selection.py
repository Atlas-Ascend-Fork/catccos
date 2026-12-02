# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check template selection without importing native Catlass extensions."""

from __future__ import annotations

import ast
import hashlib
import os
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Runtime:
    kernel_mode: str
    arch_scope: str


class BitcodeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.package = self.root / "catccos" / "tla_dist"
        source = ROOT / "catccos" / "tla_dist" / "compiler.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        functions = ast.Module(
            body=[
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name
                in {
                    "_project_root",
                    "_find_base_template",
                    "_resolve_base_bitcode",
                    "_bitcode_fingerprint",
                    "_catccos_execution_hooks",
                }
            ],
            type_ignores=[],
        )
        self.execution = SimpleNamespace(
            _new_jit_compiled_function=lambda **kwargs: None,
            _run_tla_lowering_to_mlir=None,
            resolve_bridge_extension_path=None,
            _resolve_hivm_template_bitcode=None,
            _create_stamped_hivmc_input=None,
            _cache_key=lambda **kwargs: kwargs["tlair_mlir"],
            _resolve_compile_option_from_metadata=lambda runtime, metadata: runtime,
            _runtime_metadata_from_manifest=lambda *args, **kwargs: None,
            _build_hivmc_a5_command=lambda **kwargs: kwargs,
        )
        self.scope = {
            "_execution": self.execution,
            "SINGLE_MIX_AIV": "mix_aiv_1_0",
            "PAIRED_MTE": {"mix_mte_1_1": 1, "mix_mte_1_2": 2},
            "SYNC_MODES": {"mix_aiv_1_0", "mix_mte_1_1", "mix_mte_1_2"},
            "RESOURCE_ABI": 3,
            "STATE_ABI": 1,
            "PROTOCOL_ABI": "udma-dissemination-u64-ge-v1",
            "METADATA_ABI": 2,
            "parse_runtime_metadata": lambda data: SimpleNamespace(**data),
            "__file__": str(self.package / "compiler.py"),
            "Path": Path,
            "os": os,
            "Any": object,
            "hashlib": hashlib,
            "TlaRuntimeUnavailableError": RuntimeError,
            "contextmanager": contextmanager,
            "replace": replace,
            "Iterator": Iterator,
            "bridge_path": lambda: None,
        }
        exec(compile(functions, str(source), "exec"), self.scope)
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("TLA_DIST_DSL_BASE_BITCODE", None)

    def write(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test bitcode")
        return str(path.resolve())

    def resolve(self, mode):
        return self.scope["_resolve_base_bitcode"](
            Runtime(kernel_mode=mode, arch_scope="aiv.c310" if mode == "aiv" else "aic.c310")
        )

    def test_packaged_templates_are_separated_by_mode(self):
        bc = self.package / "bc"
        aic = self.write(bc / "meta_op.aic.c310.bc")
        aiv = self.write(bc / "meta_op.aiv.c310.bc")
        mixed = self.write(bc / "meta_op.mix_aiv.c310.bc")
        self.assertEqual(self.resolve("aiv"), aiv)
        self.assertEqual(self.resolve("aic"), aic)
        self.assertEqual(self.resolve("mix"), f"{aic},{mixed}")

    def test_mix_does_not_fall_back_to_soft_barrier(self):
        bc = self.package / "bc"
        aic = self.write(bc / "meta_op.aic.c310.bc")
        aiv = self.write(bc / "meta_op.aiv.c310.bc")
        self.assertEqual(self.resolve("aic"), aic)
        self.assertEqual(self.resolve("aiv"), aiv)
        with self.assertRaisesRegex(RuntimeError, "meta_op.mix_aiv.c310.bc"):
            self.assertIsNotNone(self.resolve("mix"))

    def test_raw_build_fallback_uses_mixed_template(self):
        build = self.root / "csrc" / "mlir" / "build"
        aic = self.write(build / "tla" / "bc" / "meta_op.aic.c310.bc")
        aiv = self.write(build / "bc" / "meta_op.tla_dist.aiv.c310.bc")
        mixed = self.write(build / "bc" / "meta_op.tla_dist.mix_aiv.c310.bc")
        self.assertEqual(self.resolve("mix"), f"{aic},{mixed}")
        self.assertEqual(self.resolve("aiv"), aiv)

    def test_explicit_bitcode_override_is_preserved(self):
        explicit = self.write(self.root / "custom.bc")
        os.environ["TLA_DIST_DSL_BASE_BITCODE"] = explicit
        self.assertEqual(self.resolve("mix"), explicit)

    def test_initial_aic_cache_tracks_mixed_bitcode_changes(self):
        bc = self.package / "bc"
        aic = self.write(bc / "meta_op.aic.c310.bc")
        aiv = self.write(bc / "meta_op.aiv.c310.bc")
        self.assertEqual(self.resolve("aic"), aic)
        self.assertEqual(self.resolve("aiv"), aiv)
        mixed = Path(self.write(bc / "meta_op.mix_aiv.c310.bc"))
        with self.scope["_catccos_execution_hooks"]():

            def key(mode):
                return self.execution._cache_key(compile_option=Runtime(mode, f"{mode}.c310"), tlair_mlir="kernel")

            initial_aic = key("aic")
            initial_aiv = key("aiv")
            mixed.write_bytes(b"updated hard synchronization bitcode")
            self.assertNotEqual(key("aic"), initial_aic)
            self.assertEqual(key("aiv"), initial_aiv)

    def test_prefetch_cache_tracks_mixed_icache_before_core_assignment(self):
        bc = self.package / "bc"
        aiv = self.write(bc / "meta_op.aiv.c310.bc")
        self.assertEqual(self.resolve("aiv"), aiv)
        mixed_icache = Path(self.write(bc / "meta_op.mix_aiv.icache.c310.bc"))
        with self.scope["_catccos_execution_hooks"]():

            def key(ir):
                return self.execution._cache_key(compile_option=Runtime("aiv", "aiv.c310"), tlair_mlir=ir)

            prefetch = '"tla.arch.icache_prefetch"()'
            before = key(prefetch)
            normal = key("kernel")
            mixed_icache.write_bytes(b"updated mixed AIV prefetch bitcode")
            self.assertNotEqual(before, key(prefetch))
            self.assertEqual(normal, key("kernel"))

    def test_execution_hook_accepts_catlass_variant_keyword(self):
        bc = self.package / "bc"
        aic = self.write(bc / "meta_op.aic.c310.bc")
        mixed = self.write(bc / "meta_op.mix_aiv.c310.bc")
        execution = self.execution
        original = execution._resolve_hivm_template_bitcode
        with self.scope["_catccos_execution_hooks"]():
            runtime = Runtime("mix", "aic.c310")
            self.assertEqual(
                execution._resolve_hivm_template_bitcode(runtime, variant="normal"),
                f"{aic},{mixed}",
            )
            aic_icache = self.write(bc / "meta_op.aic.icache.c310.bc")
            mixed_icache = self.write(bc / "meta_op.mix_aiv.icache.c310.bc")
            for cores, expected in (
                ({"aic"}, f"{aic_icache},{mixed}"),
                ({"aiv"}, f"{aic},{mixed_icache}"),
                ({"aic", "aiv"}, f"{aic_icache},{mixed_icache}"),
            ):
                with self.subTest(cores=cores):
                    self.assertEqual(
                        execution._resolve_hivm_template_bitcode(runtime, icache_cores=frozenset(cores)), expected
                    )
            with self.assertRaisesRegex(RuntimeError, "print.*is not built"):
                execution._resolve_hivm_template_bitcode(runtime, variant="print")
        self.assertIs(execution._resolve_hivm_template_bitcode, original)

    def test_execution_hook_preserves_explicit_print_bitcode_override(self):
        explicit = self.write(self.root / "custom-print-with-shmem.bc")
        os.environ["TLA_DIST_DSL_BASE_BITCODE"] = explicit
        with self.scope["_catccos_execution_hooks"]():
            self.assertEqual(
                self.execution._resolve_hivm_template_bitcode(Runtime("mix", "aic.c310"), variant="print"),
                explicit,
            )

    def test_single_side_only_uses_mix_aiv_template(self):
        path = self.write(self.package / "bc/meta_op.mix_aiv.c310.bc")
        assert self.resolve("mix_aiv_1_0") == path

    def test_single_side_icache_preserves_variant(self):
        path = self.write(self.package / "bc/meta_op.mix_aiv.icache.c310.bc")
        runtime = Runtime("mix_aiv_1_0", "aiv.c310")
        assert self.scope["_resolve_base_bitcode"](runtime, icache_cores=frozenset({"aiv"})) == path

    def test_single_side_missing_template_fails(self):
        aiv = self.write(self.package / "bc/meta_op.aiv.c310.bc")
        self.assertEqual(self.resolve("aiv"), aiv)
        with self.assertRaisesRegex(RuntimeError, "mix_aiv"):
            self.fail(f"unexpected MIX template: {self.resolve('mix_aiv_1_0')}")

    def test_auto_collective_fingerprints_both_mix_aiv_variants(self):
        bc = self.package / "bc"
        aiv = Path(self.write(bc / "meta_op.aiv.c310.bc"))
        regular = Path(self.write(bc / "meta_op.mix_aiv.c310.bc"))
        icache = Path(self.write(bc / "meta_op.mix_aiv.icache.c310.bc"))

        def key():
            with self.scope["_catccos_execution_hooks"]():
                return self.execution._cache_key(
                    compile_option=Runtime("aiv", "aiv.c310"), tlair_mlir='"tla_dist.sync_all"'
                )

        before = key()
        regular.write_bytes(b"changed")
        middle = key()
        icache.write_bytes(b"changed icache")
        assert len({before, middle, key()}) == 3
        assert aiv.read_bytes() == b"test bitcode"

    def test_slot_only_mixed_kernel_fingerprints_both_core_templates(self):
        bc = self.package / "bc"
        aiv = Path(self.write(bc / "meta_op.aiv.c310.bc"))
        cube = Path(self.write(bc / "meta_op.aic.c310.bc"))
        mixed = Path(self.write(bc / "meta_op.mix_aiv.c310.bc"))
        with self.scope["_catccos_execution_hooks"]():

            def key():
                return self.execution._cache_key(
                    compile_option=Runtime("aiv", "aiv.c310"), tlair_mlir='"tla.cube" "tla.vector" "tla_dist.signal"'
                )

            initial = key()
            cube.write_bytes(b"changed cube")
            second = key()
            mixed.write_bytes(b"changed mixed aiv")
            assert len({initial, second, key()}) == 3
            assert aiv.read_bytes() == b"test bitcode"

    def test_resource_abi_change_invalidates_cached_event_allocation(self):
        mixed = Path(self.write(self.package / "bc/meta_op.mix_aiv.c310.bc"))
        with self.scope["_catccos_execution_hooks"]():

            def key():
                return self.execution._cache_key(
                    compile_option=Runtime("aiv", "aiv.c310"), tlair_mlir='"tla_dist.sync_all"'
                )

            before = key()
            self.scope["RESOURCE_ABI"] += 1
            assert key() != before
            assert mixed.read_bytes() == b"test bitcode"


if __name__ == "__main__":
    unittest.main()
