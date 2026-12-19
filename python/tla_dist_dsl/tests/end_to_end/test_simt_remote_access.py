# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run remote reads and writes against the other PE on two Ascend 950 devices."""

# Gather failures on both ranks before entering device barriers.
# ruff: noqa: BLE001

import argparse
import os
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from catccos import tla_dist  # isort: skip
from catlass import bc_compile, tla

SQ_DEPTH_BB = 8192 * 4
SQ_GUARD_BB = 10
DWQE_BB = 2
MAX_CREDITS = SQ_DEPTH_BB - SQ_GUARD_BB - 1


class Runtime:
    def __init__(self, torch):
        self.torch = torch
        self.dist = torch.distributed
        self.shmem = None
        self.device_id = None
        self.rank = self.dist.get_rank()
        self.world_size = self.dist.get_world_size()

    def check_errors(self, error):
        errors = [None] * self.world_size
        self.dist.all_gather_object(errors, error)
        failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None]
        if failures:
            raise RuntimeError("\n".join(failures))

    def compile(self, kernel, *args):
        artifact, error = None, None
        try:
            artifact = tla_dist.compile(kernel, *args)
        except Exception as exc:
            error = f"compilation failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)
        return artifact

    def launch(self, artifact, *args):
        error = None
        try:
            self.torch.npu.synchronize()
        except Exception as exc:
            error = f"input synchronization failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)
        self.shmem.aclshmem_barrier_all()
        error = None
        try:
            artifact(*args, block_num=1)
            self.torch.npu.synchronize()
        except Exception as exc:
            error = f"kernel execution failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)

    def assert_equal(self, actual, expected):
        error = None
        try:
            self.torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        except Exception as exc:
            error = f"result comparison failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)

    @contextmanager
    def allocations(self):
        tensors = []

        def allocate(shape, dtype=None):
            tensor = self.shmem.aclshmem_create_tensor(
                shape, dtype=dtype or self.torch.float32, device_id=self.device_id
            )
            tensors.append(tensor)
            return tensor

        try:
            yield allocate
        finally:
            # All kernels and comparisons finish before any rank frees memory.
            self.torch.npu.synchronize()
            self.dist.barrier()
            for tensor in reversed(tensors):
                self.shmem.aclshmem_free_tensor(tensor)


@contextmanager
def initialized_runtime(engine):
    import torch

    torch.distributed.init_process_group(backend="gloo", timeout=timedelta(seconds=180))
    try:
        shared_bc = bc_compile._resolve_cache_dir()
        with (
            TemporaryDirectory(prefix="simt-remote-access-e2e-") as cache_dir,
            patch.dict(os.environ, CATLASS_DSL_CACHE_DIR=cache_dir),
        ):
            runtime = Runtime(torch)
            error = None
            try:
                try:
                    (Path(cache_dir) / "bc").symlink_to(shared_bc, target_is_directory=True)
                    import torch_npu  # noqa: F401 - register the NPU backend

                    local_rank = int(os.environ["LOCAL_RANK"])
                    torch.npu.set_device(local_rank)
                    device_name = torch.npu.get_device_name(local_rank)
                    if "950" not in device_name:
                        raise RuntimeError(f"communication kernels require Ascend 950, got {device_name}")
                    import shmem

                    status = shmem.set_conf_store_tls(False, "")
                    if status != 0:
                        raise RuntimeError(f"set_conf_store_tls failed with status {status}")
                    uid = [shmem.aclshmem_get_unique_id() if runtime.rank == 0 else None]
                except Exception as exc:
                    error = f"setup failed: {type(exc).__name__}: {exc}"
                runtime.check_errors(error)
                runtime.dist.broadcast_object_list(uid, src=0)
                heap_size = 64 * 1024 * 1024
                if engine == "udma":
                    try:
                        native_uid = shmem.UniqueId.from_bytes(uid[0])
                        attr = shmem.InitAttr()
                        status = shmem.aclshmemx_set_attr_uniqueid_args(
                            runtime.rank, runtime.world_size, heap_size, native_uid, attr
                        )
                        if status != 0:
                            raise RuntimeError(f"aclshmemx_set_attr_uniqueid_args failed with status {status}")
                        udma = shmem.OpEngineType.UDMA
                        status = shmem.aclshmemx_set_qp_num(udma, 2)
                        if status != 0:
                            raise RuntimeError(f"aclshmemx_set_qp_num failed with status {status}")
                        attr.option_attr.data_op_engine_type = udma
                    except Exception as exc:
                        error = f"UDMA setup failed: {type(exc).__name__}: {exc}"
                    runtime.check_errors(error)
                error = None
                try:
                    if engine == "udma":
                        status = shmem.aclshmemx_init_attr(shmem.InitMode.UNIQUEID, attr)
                    else:
                        status = shmem.aclshmem_init_using_unique_id(
                            runtime.rank, runtime.world_size, heap_size, uid[0]
                        )
                    if status != 0:
                        raise RuntimeError(f"{engine} initialization returned status {status}")
                    runtime.shmem = shmem
                    runtime.device_id = local_rank
                except Exception as exc:
                    error = f"SHMEM initialization failed: {type(exc).__name__}: {exc}"
                runtime.check_errors(error)
                yield runtime
            finally:
                if runtime.shmem is not None:
                    try:
                        torch.npu.synchronize()
                    finally:
                        status = runtime.shmem.aclshmem_finalize()
                        if status != 0:
                            raise RuntimeError(f"aclshmem_finalize failed with status {status}")
    finally:
        torch.distributed.destroy_process_group()


def make_kernel(name, scope, engine):
    grouped_nbi = scope in ("warp", "block") and name.endswith("_nbi")
    if scope in ("warp", "block"):
        name += "_" + scope
    op = getattr(tla_dist, name)
    quiet = getattr(tla_dist, "quiet_" + scope, None)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
                if tla.const_expr(scope == "scalar"):
                    op(dst, src, pe)
                else:
                    with tla.vec.func(mode="simt", thread_block_dim=32):
                        if tla.const_expr(engine == "udma"):
                            params = tla_dist.params.UDMARemoteCopyParams(qp_idx=1)
                            if tla_dist.has_credit(pe, params, wqe_bb_cnt=DWQE_BB):
                                op(dst, src, pe, params)
                                quiet(pe, params)
                        elif tla.const_expr(scope == "thread"):
                            lane, _, _ = tla.arch.thread_idx()
                            if lane == 0:
                                op(dst, src, pe)
                        elif tla.const_expr(grouped_nbi):
                            op(dst, src, pe, tla_dist.params.MTERemoteCopyParams())
                        else:
                            op(dst, src, pe)

    return kernel


@tla.kernel
def via_ub(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            layout = tla.make_layout(tla.make_shape(1, 47), tla.make_stride(47, 1), layoutTag=tla.arch.RowMajor)
            ub = tla.make_tensor(tla.allocate(47, tla.Float32, tla.AddressSpace.ub, 32), layout)
            with tla.vec.func(mode="simt", thread_block_dim=1):
                tla_dist.get_nbi(ub, src, pe)
                tla_dist.put_nbi(dst, ub, pe)


@tla.kernel
def scalar_round_trip(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, simt: tla.Constexpr[bool]):
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            layout = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
            source = tla.make_tensor(src.ptr + 3, layout)
            target = tla.make_tensor(dst.ptr + 2, layout)
            if tla.const_expr(simt):
                with tla.vec.func(mode="simt", thread_block_dim=1):
                    tla_dist.p(target, tla_dist.g(source, pe), pe)
            else:
                tla_dist.p(target, tla_dist.g(source, pe), pe)


@tla.kernel
def read_translated_ptr(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            layout = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
            local_result = tla.make_tensor(dst.ptr + 2, layout)
            with tla.vec.func(mode="simt", thread_block_dim=1):
                peer_ptr = tla_dist.shmem_ptr(src.ptr_with_coord + 3, pe)
                value = tla.arch.atomic_add(peer_ptr, 0)
                tla_dist.p(local_result, value, 1 - pe)


@tla.kernel
def multi_queue_get(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        row = tla.arch.sub_block_idx()
        layout = tla.make_layout(tla.make_shape(1, 47), tla.make_stride(47, 1), layoutTag=tla.arch.RowMajor)
        source = tla.make_tensor(src.ptr + row * 47, layout)
        target = tla.make_tensor(dst.ptr + row * 64, layout)
        one = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
        pending = tla.make_tensor(dst.ptr + row * 64 + 59, one)
        before = tla.make_tensor(dst.ptr + row * 64 + 60, one)
        available = tla.make_tensor(dst.ptr + row * 64 + 62, one)
        excess = tla.make_tensor(dst.ptr + row * 64 + 63, one)
        head = tla.make_tensor(dst.ptr + row * 64, one)
        with tla.vec.func(mode="simt", thread_block_dim=32):
            lane, _, _ = tla.arch.thread_idx()
            if lane == 0:
                tla_dist.p(before, tla_dist.g(head, 1 - pe) + 3, 1 - pe)
            params = tla_dist.params.UDMARemoteCopyParams(qp_idx=row)
            tla_dist.get_nbi_block(target, source, pe, params)
            if lane == 0:
                space = tla_dist.has_credit(pe, params, MAX_CREDITS - 1)
                tla_dist.p(pending, space.to(tla.Int32), 1 - pe)
            tla_dist.quiet_block(pe, params)
            if lane == 0:
                restored = tla_dist.has_credit(pe, params, MAX_CREDITS - 1)
                oversized = tla_dist.has_credit(pe, params, MAX_CREDITS + 1)
                tla_dist.p(available, restored.to(tla.Int32), 1 - pe)
                tla_dist.p(excess, oversized.to(tla.Int32), 1 - pe)
        # The destination was read before GET. Consume the result through a
        # cache-bypassing scalar load after leaving the completed SIMT function.
        finished = tla.flag("get_complete", tla.pipes.VECTOR, tla.pipes.SCALAR)
        tla.set_flag(finished)
        tla.wait_flag(finished)
        tla.arch.store_bypass_dcache(dst.ptr + row * 64 + 61, tla.arch.load_bypass_dcache(dst.ptr + row * 64))


def run_extra(runtime, engine):
    torch = runtime.torch
    peer = 1 - runtime.rank
    cases = ("ub", "scalar p/g", "simt p/g", "simt pointer") if engine == "mte" else ("multi-qp cached get",)
    for case in cases:
        with runtime.allocations() as allocate:
            rows = 1 if engine == "mte" else 2
            dtype = torch.float32 if engine == "mte" else torch.int32
            src, dst = allocate((rows, 47), dtype), allocate((rows, 64), dtype)
            values = torch.arange(rows * 47, dtype=dtype).reshape(rows, 47)
            src.copy_(values + 100 * runtime.rank)
            dst.fill_(-1)
            args = (
                tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor),
                tla.from_dlpack(src, layout_tag=tla.arch.RowMajor),
                tla.Int32(peer),
            )
            expected = torch.full((rows, 64), -1, dtype=dtype)
            if case == "ub":
                kernel = via_ub
                expected[:, :47] = values + 100 * runtime.rank
            elif case == "simt pointer":
                kernel = read_translated_ptr
                expected[0, 2] = values[0, 3] + 100 * peer
            elif engine == "mte":
                kernel = scalar_round_trip
                args += (case == "simt p/g",)
                expected[0, 2] = values[0, 3] + 100 * runtime.rank
            else:
                kernel = multi_queue_get
                expected[:, :47] = values + 100 * peer
                expected[:, 59] = 0
                expected[:, 60] = 2
                expected[:, 61] = expected[:, 0]
                expected[:, 62] = 1
                expected[:, 63] = 0
            artifact = runtime.compile(kernel, *args)
            runtime.launch(artifact, *args[:3])
            runtime.shmem.aclshmem_barrier_all()
            runtime.assert_equal(dst, expected)
            if runtime.rank == 0:
                print(f"PASS {engine}/{case}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("mte", "udma"), default="mte")
    engine = parser.parse_args().engine
    if os.environ.get("WORLD_SIZE") != "2" or "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    with initialized_runtime(engine) as runtime:
        torch = runtime.torch
        peer = 1 - runtime.rank
        run_extra(runtime, engine)
        for scope in ("thread", "warp", "block", "scalar") if engine == "mte" else ("warp", "block"):
            names = ("get", "put") if scope == "scalar" else ("get_nbi", "put_nbi")
            if engine == "mte" and scope != "scalar":
                names += ("get", "put")
            for name in names:
                with runtime.allocations() as allocate:
                    src, dst = allocate((1, 47)), allocate((1, 64))
                    values = torch.arange(47, dtype=torch.float32).reshape(1, 47)
                    src.copy_(values + 100 * runtime.rank)
                    dst.fill_(-1)
                    args = (
                        tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor),
                        tla.from_dlpack(src, layout_tag=tla.arch.RowMajor),
                        tla.Int32(peer),
                    )
                    artifact = runtime.compile(make_kernel(name, scope, engine), *args)
                    runtime.launch(artifact, *args)
                    runtime.shmem.aclshmem_barrier_all()
                    expected = torch.full((1, 64), -1, dtype=torch.float32)
                    expected[:, :47] = values + 100 * peer
                    runtime.assert_equal(dst, expected)
                    if runtime.rank == 0:
                        print(f"PASS {engine}/{scope}/{name}", flush=True)


if __name__ == "__main__":
    main()
