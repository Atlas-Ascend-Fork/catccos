# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the actual E2E kernels without initializing SHMEM or an NPU."""

import runpy
import subprocess
from pathlib import Path

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla

from catccos import tla_dist
from catccos._rdma import _get_rdma_config
from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile

MODULES = {
    transport: runpy.run_path(str(Path(__file__).parent / f"end_to_end/test_remote_copy_{transport}.py"))
    for transport in ("rdma", "udma")
}


@pytest.fixture(scope="module")
def require_rdma():
    if _get_rdma_config().backend == "NONE":
        pytest.skip("SHMEM has no active RDMA backend")


def kernel_args(module, test):
    def tensor(stride):
        value = tla.make_fake_tensor(
            tla.Float32,
            (test.total_rows, stride),
            (stride, 1),
            addrspace=tla.AddressSpace.gm,
            layout_tag=tla.arch.RowMajor,
        )
        return value.mark_layout_dynamic() if test.dynamic else value

    args = [tensor(test.dst_stride), tensor(test.src_stride)]
    if test.kernel in (module["quiet_observe"], module["get_then_put"]):
        args.append(tensor(test.dst_stride))
    if test.name.startswith("credit/"):
        args.append(
            tla.make_fake_tensor(tla.Int32, (1, 5), (5, 1), addrspace=tla.AddressSpace.gm, layout_tag=tla.arch.RowMajor)
        )
    args.append(tla.Int32(1))
    if test.kernel is module["empty_copy"]:
        args.append(tla.Int32(0))
    args.append(test.case)
    return tuple(args)


@pytest.mark.parametrize(
    "transport,test",
    [
        pytest.param(transport, test, id=f"{transport}/{test.name}")
        for transport, module in MODULES.items()
        for test in module["iter_cases"]()
    ],
)
def test_e2e_kernel_compiles(tmp_path, transport, test):
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build the DSL compiler to run this test")
    module = MODULES[transport]
    source = tmp_path / "kernel.mlir"
    source.write_text(test.kernel.dump_mlir(type_args=kernel_args(module, test)))
    command = [str(compiler), str(source), "-o", "-"]
    if transport == "rdma":
        command.append("--rdma-backend=XSCALE")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "tla_dist." not in result.stdout
    if test.name.startswith("credit/"):
        assert result.stdout.count("call @shmem_udma_has_credit(") == 4
        assert result.stdout.index("call @shmem_udma_put_ro(") < result.stdout.index("call @shmem_udma_put_so(")
        assert result.stdout.count("call @shmem_udma_quiet(") == 1
        return
    quiet_count = 2 if test.kernel is module["get_then_put"] else 3 if test.kernel is module["repeated_quiet"] else 1
    assert result.stdout.count(f"call @shmem_{transport}_quiet(") == quiet_count
    expected = {"get", "put"} if test.kernel in (module["mixed_get_put"], module["get_then_put"]) else {test.case.mode}
    suffixes = ("",)
    if test.name.startswith("action/"):
        suffixes = ("_defer_ro", "_submit_so_fence") if test.case.ordered else ("_defer", "_submit")
    for suffix in suffixes:
        directions = {
            direction
            for direction in ("get", "put")
            if f"call @shmem_{transport}_{direction}{suffix}(" in result.stdout
        }
        assert directions == expected


@pytest.mark.parametrize(
    "transport,test",
    [
        pytest.param(transport, test, id=f"{transport}/{test.name}")
        for transport, module in MODULES.items()
        for test in module["iter_cases"]()
        if transport == "rdma" or test.name.startswith(("basic/", "multi-qp/", "action/", "credit/"))
    ],
)
def test_e2e_kernel_links(kernel_cache, transport, test, request):
    from catlass import execution

    if transport == "rdma":
        request.getfixturevalue("require_rdma")
    if execution._find_hivmc_a5() is None:
        pytest.skip("configure CANN to check device linkage")
    artifact = tla_dist.compile(test.kernel, *kernel_args(MODULES[transport], test))
    assert artifact.kernel_binary_path.is_file()


@pytest.mark.parametrize("scope", ["warp", "block", "multi-qp"])
def test_simt_credit_kernel_links(kernel_cache, scope):
    from catlass import execution

    if execution._find_hivmc_a5() is None:
        pytest.skip("configure CANN to check device linkage")
    module = runpy.run_path(str(Path(__file__).parent / "end_to_end/test_simt_remote_access.py"))
    if scope == "multi-qp":
        kernel = module["multi_queue_get"]
        rows, dtype = 2, tla.Int32
    else:
        kernel = module["make_kernel"]("put_nbi", scope, "udma")
        rows, dtype = 1, tla.Float32

    def tensor(columns):
        return tla.make_fake_tensor(
            dtype, (rows, columns), (columns, 1), addrspace=tla.AddressSpace.gm, layout_tag=tla.arch.RowMajor
        )

    artifact = tla_dist.compile(kernel, tensor(64), tensor(47), tla.Int32(1))
    assert artifact.kernel_binary_path.is_file()
