# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run standalone UDMA tests with torchrun."""

# Stage failures are gathered and raised on every rank before continuing.
# ruff: noqa: BLE001

import argparse
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from catlass import bc_compile, tla

from catccos import tla_dist

# (rows, columns, source row stride, destination row stride, dynamic ABI)
GEOMETRIES = {
    "tail-padded-static": (5, 13, 24, 32, False),
    "tail-padded-dynamic": (5, 13, 24, 32, True),
}
SENTINEL = -1024.0
SQ_DEPTH_BB = 8192 * 4
SQ_GUARD_BB = 10
EMPTY_SQ_CREDITS = SQ_DEPTH_BB - SQ_GUARD_BB - 1
POST_QUIET_CREDITS = EMPTY_SQ_CREDITS - 1


@dataclass(frozen=True)
class RemoteCase:
    rows: int
    columns: int
    mode: str
    mixed_kernel: bool = False


@dataclass(frozen=True)
class MultiSubmitRemoteCase(RemoteCase):
    count: int = 2
    rounds: int = 3
    aggregate: bool = False
    ordered: bool = False


@tla.jit
def make_control(offset: tla.Constexpr[bool] = False, elements: tla.Constexpr[int] = 64):
    if tla.const_expr(offset):
        ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32)
        root = tla.make_tensor(
            ptr, tla.make_layout(tla.make_shape(2, 64), tla.make_stride(64, 1), layoutTag=tla.arch.RowMajor)
        )
        return tla.tile_view(root, tla.make_shape(1, 64), tla.make_coord(1, 0))
    ptr = tla.allocate(elements, tla.Float32, tla.AddressSpace.ub, 32)
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(1, elements), tla.make_stride(elements, 1), layoutTag=tla.arch.RowMajor)
    )


@tla.jit
def submit_remote(dst, src, pe, params, mode: tla.Constexpr[str]):
    if tla.const_expr(mode == "get"):
        tla_dist.get_nbi(dst, src, pe, params)
    else:
        tla_dist.put_nbi(dst, src, pe, params)


@tla.jit
def submit_batch(dst, src, pe, params, iteration, case: tla.Constexpr[MultiSubmitRemoteCase]):
    shape = tla.make_shape(case.rows, case.columns)
    if tla.const_expr(case.aggregate):
        state = tla_dist.params.SubmitState()
        if tla.const_expr(case.ordered):
            defer_config = tla_dist.params.UDMAOpConfig(order=tla_dist.params.UDMAOrder.RO)
            submit_config = tla_dist.params.UDMAOpConfig(order=tla_dist.params.UDMAOrder.SO, fence=True)
        else:
            defer_config = tla_dist.params.UDMAOpConfig()
            submit_config = tla_dist.params.UDMAOpConfig()
        defer = tla_dist.params.UDMARemoteCopyParams(
            ub_workspace=params.ub_workspace,
            event_id=0,
            action=tla_dist.params.Action.DEFER,
            submit_state=state,
            op_config=defer_config,
        )
        submit = tla_dist.params.UDMARemoteCopyParams(
            ub_workspace=params.ub_workspace,
            event_id=0,
            action=tla_dist.params.Action.SUBMIT,
            submit_state=state,
            op_config=submit_config,
        )
    for index in tla.range(case.count):
        coord = tla.make_coord(iteration * case.count + index, 0)
        source = tla.tile_view(src, shape, coord)
        target = tla.tile_view(dst, shape, coord)
        if tla.const_expr(case.aggregate):
            if index + 1 == case.count:
                submit_remote(target, source, pe, submit, case.mode)
            else:
                submit_remote(target, source, pe, defer, case.mode)
        else:
            submit_remote(target, source, pe, params, case.mode)


@tla.kernel
def copy_kernel(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control()
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    shape = tla.make_shape(case.rows, case.columns)
    source = tla.tile_view(src, shape, tla.make_coord(0, 0))
    target = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    if tla.const_expr(case.mixed_kernel):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            submit_remote(target, source, pe, params, case.mode)
            tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.kernel
def multi_qp(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control()
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        qp = tla.arch.sub_block_idx()
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=qp, ub_workspace=control, event_id=0)
        shape = tla.make_shape(case.rows, case.columns)
        source = tla.tile_view(src, shape, tla.make_coord(qp, 0))
        target = tla.tile_view(dst, shape, tla.make_coord(qp, 0))
        tla_dist.sync_all()
        submit_remote(target, source, pe, params, case.mode)
        tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.kernel
def remote_copy_ub_offset(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(True)
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    shape = tla.make_shape(case.rows, case.columns)
    source = tla.tile_view(src, shape, tla.make_coord(0, 0))
    target = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    with tla.vector():
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            submit_remote(target, source, pe, params, case.mode)
            tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.jit
def observe_batch(dst, observed, local, load, store, iteration, case: tla.Constexpr[MultiSubmitRemoteCase]):
    shape = tla.make_shape(case.rows, case.columns)
    for index in tla.range(case.count):
        coord = tla.make_coord(iteration * case.count + index, 0)
        tile = tla.tile_view(dst, shape, coord)
        output = tla.tile_view(observed, shape, coord)
        tla.copy(local, tile)
        tla.set_flag(load)
        tla.wait_flag(load)
        tla.copy(output, local)
        tla.set_flag(store)
        tla.wait_flag(store)


@tla.kernel
def quiet_observe(
    dst: tla.Tensor, src: tla.Tensor, observed: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[MultiSubmitRemoteCase]
):
    # Padded rows each require one 64-byte WQE. Use exact capacity.
    control = make_control(elements=case.count * case.rows * 16 if case.aggregate else 64)
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    padded = ((case.columns + 7) // 8) * 8
    local_ptr = tla.allocate(case.rows * padded, tla.Float32, tla.AddressSpace.ub, 32)
    local = tla.make_tensor(
        local_ptr,
        tla.make_layout(
            tla.make_shape(case.rows, padded),
            tla.make_stride(padded, 1),
            origin_shape=tla.make_shape(case.rows, case.columns),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    # Observation uses separate scratch and event IDs from UDMA submission.
    load = tla.flag("observe_load", tla.pipes.MTE2, tla.pipes.MTE3, id=1)
    store = tla.flag("observe_store", tla.pipes.MTE3, tla.pipes.MTE2, id=1)
    with tla.vector():
        tla_dist.sync_all()
        for iteration in tla.range(case.rounds):
            if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
                submit_batch(dst, src, pe, params, iteration, case)
                tla_dist.quiet(pe, params)
                if tla.const_expr(case.mode == "get"):
                    observe_batch(dst, observed, local, load, store, iteration, case)
            # PUT receivers read only after every sender has completed its quiet.
            tla_dist.sync_all()
            if tla.const_expr(case.mode == "put"):  # noqa: SIM102 - compile-time branch before device predicate
                if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
                    observe_batch(dst, observed, local, load, store, iteration, case)
            tla_dist.sync_all()


@tla.kernel
def get_then_put(
    dst: tla.Tensor, src: tla.Tensor, temporary: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]
):
    control = make_control()
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    shape = tla.make_shape(case.rows, case.columns)
    coord = tla.make_coord(0, 0)
    source = tla.tile_view(src, shape, coord)
    target = tla.tile_view(dst, shape, coord)
    tmp = tla.tile_view(temporary, shape, coord)
    with tla.vector():
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.get_nbi(tmp, source, pe, params)
            tla_dist.quiet(pe, params)
            tla_dist.put_nbi(target, tmp, pe, params)
            tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.kernel
def mixed_get_put(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control()
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    shape = tla.make_shape(case.rows, case.columns)
    get_coord = tla.make_coord(0, 0)
    put_coord = tla.make_coord(1, 0)
    get_src = tla.tile_view(src, shape, get_coord)
    get_dst = tla.tile_view(dst, shape, get_coord)
    put_src = tla.tile_view(src, shape, put_coord)
    put_dst = tla.tile_view(dst, shape, put_coord)
    with tla.vector():
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.get_nbi(get_dst, get_src, pe, params)
            tla_dist.put_nbi(put_dst, put_src, pe, params)
            tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.kernel
def empty_copy(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, empty_rows: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control()
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    layout = tla.make_layout(
        tla.make_shape(case.rows, case.columns),
        tla.make_stride(case.columns, 1),
        origin_shape=tla.make_shape(empty_rows, case.columns),
        layoutTag=tla.arch.RowMajor,
    )
    source = tla.make_tensor(src.ptr, layout)
    target = tla.make_tensor(dst.ptr, layout)
    with tla.vector():
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.get_nbi(target, source, pe, params)
            tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.kernel
def repeated_quiet(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control()
    params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=control, event_id=0)
    shape = tla.make_shape(case.rows, case.columns)
    source = tla.tile_view(src, shape, tla.make_coord(0, 0))
    target = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    with tla.vector():
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.quiet(pe, params)
            tla_dist.get_nbi(target, source, pe, params)
            tla_dist.quiet(pe, params)
            tla_dist.quiet(pe, params)
        tla_dist.sync_all()


@tla.kernel
def credit_order(dst: tla.Tensor, src: tla.Tensor, checks: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control()
    data = tla_dist.params.UDMARemoteCopyParams(
        ub_workspace=control, event_id=0, op_config=tla_dist.params.UDMAOpConfig(order=tla_dist.params.UDMAOrder.RO)
    )
    ready = tla_dist.params.UDMARemoteCopyParams(
        ub_workspace=control, event_id=0, op_config=tla_dist.params.UDMAOpConfig(order=tla_dist.params.UDMAOrder.SO)
    )
    shape = tla.make_shape(1, case.columns)
    marker = tla.make_coord(case.rows - 1, 0)
    with tla.vector():
        payload_ptr = tla.recast_ptr(dst.ptr, dtype=tla.Int32) + (case.rows - 2) * case.columns
        tla_dist.sync_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            available = tla_dist.has_credit(pe, data, POST_QUIET_CREDITS)
            excess = tla_dist.has_credit(pe, data, EMPTY_SQ_CREDITS + 1)
            for index in tla.range(case.rows - 1):
                coord = tla.make_coord(index, 0)
                tla_dist.put_nbi(tla.tile_view(dst, shape, coord), tla.tile_view(src, shape, coord), pe, data)
            busy = tla_dist.has_credit(pe, data, POST_QUIET_CREDITS)
            flag = tla.tile_view(dst, shape, marker)
            tla_dist.put_nbi(flag, tla.tile_view(src, shape, marker), pe, ready)
            tla_dist.wait(flag, SENTINEL)
            payload = tla.arch.load_bypass_dcache(payload_ptr)
            tla_dist.quiet(pe, data)
            restored = tla_dist.has_credit(pe, data, POST_QUIET_CREDITS)
            checks[0, 0] = available.to(tla.Int32)
            checks[0, 1] = excess.to(tla.Int32)
            checks[0, 2] = busy.to(tla.Int32)
            checks[0, 3] = restored.to(tla.Int32)
            checks[0, 4] = payload
        tla_dist.sync_all()


def _tensor(tensor, dynamic):
    result = tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)
    return result.mark_layout_dynamic() if dynamic else result


def _source(runtime, rank, rows, columns):
    # Exact integer FP32 values distinguish rank, row and column permutations.
    return runtime.torch.arange(rows * columns, dtype=runtime.torch.float32).reshape(rows, columns) + 256 * rank


def _run(runtime, allocate, test):
    case = test.case
    rows, columns = case.rows, case.columns
    total_rows = test.total_rows
    prefix = 1 if test.offset else 0
    pe = (runtime.rank + 1) % runtime.world_size
    previous = (runtime.rank - 1) % runtime.world_size
    error = None
    observed, temporary = None, None
    try:
        source_root = allocate((total_rows + prefix, test.src_stride))
        destination_root = allocate((total_rows + prefix, test.dst_stride))
        source_root.fill_(SENTINEL)
        destination_root.fill_(SENTINEL)
        source, destination = source_root[prefix:], destination_root[prefix:]
        values = _source(runtime, runtime.rank, total_rows, columns)
        source[:, :columns].copy_(values)
        args = [_tensor(destination, test.dynamic), _tensor(source, test.dynamic)]
        if test.kernel is quiet_observe:
            observed = runtime.torch.full_like(destination, SENTINEL)
            args.append(_tensor(observed, test.dynamic))
        elif test.kernel is credit_order:
            checks = runtime.torch.full((1, 5), -1, dtype=runtime.torch.int32, device=destination.device)
            args.append(_tensor(checks, False))
        elif test.kernel is get_then_put:
            temporary = allocate((total_rows, test.dst_stride))
            temporary.fill_(SENTINEL)
            args.append(_tensor(temporary, test.dynamic))
        args.append(tla.Int32(pe))
        if test.kernel is empty_copy:
            args.append(tla.Int32(0))
        args.append(case)
    except Exception as exc:
        error = f"input preparation failed: {type(exc).__name__}: {exc}"
    runtime.check_errors(error)
    artifact = runtime.compile(test.kernel, *args)
    runtime.launch(artifact, *args[:-1])

    expected = runtime.torch.full((total_rows, test.dst_stride), SENTINEL)
    if test.kernel is mixed_get_put:
        expected[:rows, :columns] = _source(runtime, pe, total_rows, columns)[:rows]
        expected[rows:, :columns] = _source(runtime, previous, total_rows, columns)[rows:]
    elif test.kernel is get_then_put:
        # The PE sends our own data back after completing its GET.
        expected[:, :columns] = values
    elif test.kernel is not empty_copy:
        source_rank = pe if case.mode == "get" else previous
        expected[:, :columns] = _source(runtime, source_rank, total_rows, columns)
    runtime.assert_equal(destination, expected)
    if test.kernel is credit_order:
        actual = checks.cpu().tolist()[0]
        wanted = [1, 0, 0, 1, expected[-2, 0].view(runtime.torch.int32).item()]
        runtime.check_errors(
            None if actual == wanted else f"initial/excess/busy/restored/payload: {actual}, expected {wanted}"
        )
    if observed is not None:
        runtime.assert_equal(observed, expected)
    if temporary is not None:
        expected_tmp = runtime.torch.full((total_rows, test.dst_stride), SENTINEL)
        expected_tmp[:, :columns] = _source(runtime, pe, total_rows, columns)
        runtime.assert_equal(temporary, expected_tmp)
    expected_source = runtime.torch.full((total_rows + prefix, test.src_stride), SENTINEL)
    expected_source[prefix:, :columns] = values
    runtime.assert_equal(source_root, expected_source)
    if prefix:
        runtime.assert_equal(destination_root[:prefix], runtime.torch.full((prefix, test.dst_stride), SENTINEL))


class Runtime:
    def __init__(self, torch):
        self.torch = torch
        self.dist = torch.distributed
        self.shmem = None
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
def initialized_runtime():
    import torch

    torch.distributed.init_process_group(backend="gloo", timeout=timedelta(seconds=180))
    try:
        template_cache = bc_compile._resolve_cache_dir()
        with (
            TemporaryDirectory(prefix="udma-e2e-") as cache_dir,
            patch.dict(os.environ, CATLASS_DSL_CACHE_DIR=cache_dir),
        ):
            (Path(cache_dir) / "bc").symlink_to(template_cache, target_is_directory=True)
            runtime = Runtime(torch)
            shmem_initialized = False
            error = None
            try:
                try:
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
                error = None
                try:
                    native_uid = shmem.UniqueId.from_bytes(uid[0])
                    attr = shmem.InitAttr()
                    status = shmem.aclshmemx_set_attr_uniqueid_args(
                        runtime.rank, runtime.world_size, 64 * 1024 * 1024, native_uid, attr
                    )
                    if status != 0:
                        raise RuntimeError(f"aclshmemx_set_attr_uniqueid_args failed with status {status}")
                    engine = shmem.OpEngineType.UDMA
                    status = shmem.aclshmemx_set_qp_num(engine, 2)
                    if status != 0:
                        raise RuntimeError(f"aclshmemx_set_qp_num failed with status {status}")
                    attr.option_attr.data_op_engine_type = engine
                    status = shmem.aclshmemx_init_attr(shmem.InitMode.UNIQUEID, attr)
                    if status != 0:
                        raise RuntimeError(f"aclshmemx_init_attr failed with status {status}")
                except Exception as exc:
                    error = f"SHMEM initialization failed: {type(exc).__name__}: {exc}"
                runtime.check_errors(error)
                shmem_initialized = True
                runtime.shmem = shmem
                runtime.device_id = local_rank
                yield runtime
            finally:
                if shmem_initialized:
                    torch.npu.synchronize()
                    status = shmem.aclshmem_finalize()
                    if status != 0:
                        raise RuntimeError(f"aclshmem_finalize failed with status {status}")
    finally:
        torch.distributed.destroy_process_group()


@dataclass(frozen=True)
class RunCase:
    name: str
    kernel: object
    case: RemoteCase
    src_stride: int
    dst_stride: int
    dynamic: bool = False
    offset: bool = False

    @property
    def total_rows(self):
        if isinstance(self.case, MultiSubmitRemoteCase):
            return self.case.rows * self.case.count * self.case.rounds
        if self.kernel in (mixed_get_put, multi_qp):
            return 2 * self.case.rows
        return self.case.rows


def iter_cases():
    for mode in ("get", "put"):
        yield RunCase(f"multi-qp/mte3/{mode}", multi_qp, RemoteCase(8, 16, mode, mixed_kernel=True), 16, 16)
    for mode in ("get", "put"):
        yield RunCase(f"basic/mte3/{mode}", copy_kernel, RemoteCase(8, 16, mode), 16, 16)
    # Layout handling is shared by the submission paths.
    for name in ("tail-padded-static", "tail-padded-dynamic"):
        rows, columns, src_stride, dst_stride, dynamic = GEOMETRIES[name]
        yield RunCase(f"layout/{name}", copy_kernel, RemoteCase(rows, columns, "get"), src_stride, dst_stride, dynamic)
    yield RunCase("mixed-aiv/mte3/get", copy_kernel, RemoteCase(8, 16, "get", mixed_kernel=True), 16, 16)
    # Two tiles per quiet, three rounds, with GM storage offsets.
    for mode in ("get", "put"):
        for variant in (None, "default", "ordered"):
            name = f"action/{variant}" if variant else "batch-one-quiet"
            yield RunCase(
                f"{name}/mte3/{mode}",
                quiet_observe,
                MultiSubmitRemoteCase(8, 13, mode, aggregate=variant is not None, ordered=variant == "ordered"),
                16,
                20,
                dynamic=True,
                offset=True,
            )
    yield RunCase("ordering/mte3/mixed", mixed_get_put, RemoteCase(5, 13, "get"), 24, 32, dynamic=True)
    yield RunCase("ordering/mte3/dependency", get_then_put, RemoteCase(5, 13, "get"), 24, 32, dynamic=True)
    yield RunCase("boundary/ub-offset", remote_copy_ub_offset, RemoteCase(8, 16, "get"), 16, 16)
    yield RunCase("boundary/empty", empty_copy, RemoteCase(8, 16, "get"), 16, 16)
    yield RunCase("boundary/repeated-quiet", repeated_quiet, RemoteCase(8, 16, "get"), 16, 16)
    yield RunCase("credit/order", credit_order, RemoteCase(4, 16, "put"), 16, 16)
    yield RunCase("credit/wrap", credit_order, RemoteCase(2 * SQ_DEPTH_BB + 5, 16, "put"), 16, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list cases without initializing SHMEM or an NPU")
    parser.add_argument("--case", default="", help="run cases whose names contain this substring")
    args = parser.parse_args()
    cases = [case for case in iter_cases() if args.case in case.name]
    if not cases:
        parser.error(f"no cases match {args.case!r}")
    if args.list:
        for case in cases:
            print(case.name)
        print(f"{len(cases)} cases")
        return 0
    if int(os.environ.get("WORLD_SIZE", "1")) < 2 or "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2 (or more ranks)")

    with initialized_runtime() as runtime:
        passed = 0
        for test in cases:
            if runtime.rank == 0:
                print(f"RUN  {test.name}", flush=True)
            try:
                with runtime.allocations() as allocate:
                    _run(runtime, allocate, test)
            except Exception as exc:
                if runtime.rank == 0:
                    print(f"FAIL {test.name}: {exc}\n{passed} passed, 1 failed", flush=True)
                raise
            passed += 1
            if runtime.rank == 0:
                print(f"PASS {test.name}", flush=True)
        if runtime.rank == 0:
            print(f"{passed} passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
