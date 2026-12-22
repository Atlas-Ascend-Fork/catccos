# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify or benchmark the Ascend 950 fused AllToAll -> MatMul on every rank."""

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np


EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES))

SCALE_GROUP = 32
HOST_TILE_ROWS = 256
CHECK_BLOCK_ELEMENTS = 16 * 1024 * 1024
TILE_M = 256
TILE_N = 256
UINT32_MAX = 2**32 - 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=513, help="Rows of C on each destination rank")
    parser.add_argument("--n", type=int, default=256, help="Columns of C on each destination rank")
    parser.add_argument("--k", type=int, default=256, help="Total K after AllToAll")
    parser.add_argument("--format", choices=("mxfp8", "bf16"), default="mxfp8")
    parser.add_argument("--window-rows", type=int, default=512, help="Rows in a full window (multiple of 256)")
    parser.add_argument("--ring-slots", type=int, default=4, help="Receive windows kept per remote source")
    parser.add_argument("--rank-size", type=int, default=2, help="Rank count for --dump-tlair")
    parser.add_argument("--group-size", type=int, help="Ranks per node for UDMA/RDMA; 0 selects single-node MTE")
    parser.add_argument("--shmem-port", type=int, help="SHMEM bootstrap port on torchrun MASTER_ADDR")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed launches with --benchmark (default: 5)")
    parser.add_argument("--iterations", type=int, default=50, help="Timed launches with --benchmark (default: 50)")
    parser.add_argument("--cache-dir", type=Path, default=EXAMPLES / "fusion_ops/artifacts/runtime-cache")
    parser.add_argument("--force-recompile", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dump-tlair", action="store_true", help="Print the mixed kernel IR without launching")
    mode.add_argument("--benchmark", action="store_true", help="Measure fused latency and effective AllToAll bandwidth")
    return parser


def _validate(args, rank_size) -> None:
    if rank_size not in (2, 4, 8, 16, 32):
        raise ValueError("rank size must be 2, 4, 8, 16 or 32")
    if args.benchmark and min(args.warmup, args.iterations) < 1:
        raise ValueError("--benchmark requires positive --warmup and --iterations")
    if min(args.m, args.n, args.k, args.window_rows) < 1 or args.ring_slots < 2:
        raise ValueError("M, N, K and window rows must be positive; at least two ring slots are needed")
    if args.window_rows % TILE_M:
        raise ValueError("window rows must be a multiple of 256")
    if args.n % 16 or args.k % rank_size:
        raise ValueError("N must be divisible by 16 and K must be divisible by rank size")
    local_k = args.k // rank_size
    if args.format == "mxfp8" and local_k % 64:
        raise ValueError("MXFP8 K/rank_size must be divisible by 64")
    input_rows = rank_size * args.m
    if (
        max(
            input_rows,
            args.n * args.k,
            args.m * args.n,
            args.ring_slots * (rank_size - 1) * args.window_rows * local_k,
        )
        >= 2**31
    ):
        raise ValueError("A row count and B, C and ring element counts must fit a signed 32-bit integer")


def _tiling(args, rank_size, local_size=None):
    from common import TilingParams
    from common.shmem_utils import resolve_group_size

    _validate(args, rank_size)
    group = args.group_size if args.group_size is not None else (local_size or min(rank_size, 16))
    group = resolve_group_size(group, rank_size, local_size)
    mx = args.format == "mxfp8"
    if mx:
        # 让 K 块和对应的缩放因子都落在同一个源分片内。
        local_k = args.k // rank_size
        tile_k = next(t for t in (256, 128, 64) if local_k % t == 0)
        l0_k = min(128, tile_k)
        scale_factor = next(f for f in (4, 3, 2, 1) if local_k % (tile_k * f) == 0)
    else:
        tile_k, l0_k, scale_factor = 128, 64, 1

    return TilingParams(
        use_mx=mx,
        group_size=group,
        l1_tm=TILE_M,
        l1_tn=TILE_N,
        l1_tk=tile_k,
        l0_tm=TILE_M,
        l0_tn=TILE_N,
        l0_tk=l0_k,
        scale_factor_k=scale_factor,
    )


def _tensor_specs(args, rank_size, group_size):
    from catlass import tla
    from common.comm.tile.hierarchical_ready import MAX_AIC_COUNT, READY_STRIDE

    mx = args.format == "mxfp8"
    operand = tla.Float8E4M3FN if mx else tla.BFloat16
    local_k = args.k // rank_size
    input_rows = rank_size * args.m
    # 本卡分片直接从 A 读取，接收环只存放远端分片。
    ring_rows = args.ring_slots * (rank_size - 1) * args.window_rows
    remote_peers = rank_size - group_size if group_size else 0
    tx_slots = remote_peers * args.ring_slots
    tx_rows = tx_slots * args.window_rows
    ctrl_rows = 3 * rank_size + 2 + MAX_AIC_COUNT
    if tx_slots:
        ctrl_rows = (ctrl_rows + 7) // 8 * 8 + tx_slots
    row, col = tla.arch.RowMajor, tla.arch.ColumnMajor
    unused = (tla.BFloat16, (1, 1), row)

    def scale_a(rows):
        return (tla.Float8E8M0, (rows, local_k // SCALE_GROUP), tla.arch.RowMajorMxScaleA) if mx else unused

    return (
        (operand, (input_rows, local_k), row),
        (operand, (args.k, args.n), col),
        scale_a(input_rows),
        (tla.Float8E8M0, (args.k // SCALE_GROUP, args.n), tla.arch.ColMajorMxScaleB) if mx else unused,
        (operand, (ring_rows, local_k), row),
        scale_a(ring_rows),
        (tla.BFloat16, (args.m, args.n), row),
        (tla.Int32, (ctrl_rows, READY_STRIDE), row),
        (operand, (tx_rows, local_k), row) if tx_rows else unused,
        scale_a(tx_rows) if tx_rows else unused,
    )


def dump_tlair(args=None) -> str:
    """生成与运行时张量布局一致的内核 IR。"""
    from catccos import tla_dist  # noqa: F401
    from catlass import tla
    from catlass.core_api import _remap_tensor_like_prefix_fields_for_layout_trees, _resolve_arch_layout_tag
    from common.dgemm.kernel.alltoall_matmul import alltoall_matmul

    args = args or _parser().parse_args([])
    rank_size = args.rank_size
    tiling = _tiling(args, rank_size)
    tensors = []
    for dtype, shape, tag in _tensor_specs(args, rank_size, tiling.group_size):
        token = _resolve_arch_layout_tag(tag, for_op="alltoall_matmul")
        layout = _remap_tensor_like_prefix_fields_for_layout_trees(shape, dtype.dtype, token)
        tensor = tla.make_fake_tensor(
            dtype, layout.shape, layout.stride, origin_shape=shape, coord=(0, 0), layout_tag=tag
        )
        tensors.append(tensor.mark_layout_dynamic())
    samples = (*tensors, tla.Int32(0), tla.Int64(0), rank_size, args.window_rows, args.ring_slots, tiling)
    return alltoall_matmul.dump_mlir(type_args=samples)


def _prepare_operand(rows, k, seed, fmt):
    """生成输入编码、可选缩放因子和解码后的参考值。"""
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, 9, size=(rows, k), dtype=np.uint8)
    values = (indices.astype(np.float32) - 4) * 0.25
    if fmt == "bf16":
        bits = (values.view(np.uint32) >> 16).astype(np.uint16)
        return bits, None, values
    lut = np.array([0xB8, 0xB4, 0xB0, 0xA8, 0, 0x28, 0x30, 0x34, 0x38], dtype=np.uint8)
    exponents = rng.integers(-1, 2, size=(rows, k // SCALE_GROUP), dtype=np.int16)
    scales = (exponents + 127).astype(np.uint8)
    decoded = np.ldexp(values.reshape(rows, -1, SCALE_GROUP), exponents[:, :, None]).reshape(rows, k)
    return lut[indices], scales, decoded


def _a_shard(args, src, dst, rank_size, first=0):
    rows = min(HOST_TILE_ROWS, args.m - first)
    return _prepare_operand(rows, args.k // rank_size, (1000, src, dst, first), args.format)


def _expected_output(args, rank, rank_size, decoded_b):
    # 沿 K 维按源 rank 拼接 A 分片，再与 B 相乘得到参考结果。
    expected = np.empty((args.m, args.n), dtype=np.float32)
    width = args.k // rank_size
    for first in range(0, args.m, HOST_TILE_ROWS):
        rows = min(HOST_TILE_ROWS, args.m - first)
        a = np.empty((rows, args.k), dtype=np.float32)
        for src in range(rank_size):
            a[:, src * width : (src + 1) * width] = _a_shard(args, src, rank, rank_size, first)[2]
        out = expected[first : first + rows]
        np.matmul(a, decoded_b.T, out=out)
        # 按 BF16 写回规则舍入，恰好居中时取偶数。
        bits = out.view(np.uint32)
        bits += 0x7FFF + ((bits >> 16) & 1)
        bits &= np.uint32(0xFFFF0000)
    return expected


def _prepare_inputs(args, rank, rank_size, a, b, sa, sb):
    """按目标 rank 填充输入，并生成本卡的参考结果。"""
    import torch

    mx = args.format == "mxfp8"

    def as_tensor(data):
        if mx:
            return torch.from_numpy(data.view(np.int8))
        return torch.from_numpy(data.view(np.int16)).view(torch.bfloat16)

    for dst in range(rank_size):
        for first in range(0, args.m, HOST_TILE_ROWS):
            block, scale, _ = _a_shard(args, rank, dst, rank_size, first)
            start = dst * args.m + first
            rows = slice(start, start + len(block))
            a[rows].copy_(as_tensor(block))
            if mx:
                sa[rows].copy_(as_tensor(scale))

    decoded_b = np.empty((args.n, args.k), dtype=np.float32)
    for first in range(0, args.n, HOST_TILE_ROWS):
        count = min(HOST_TILE_ROWS, args.n - first)
        block, scale, decoded = _prepare_operand(count, args.k, (10000, rank, first), args.format)
        rows = slice(first, first + count)
        b[rows].copy_(as_tensor(block))
        decoded_b[rows] = decoded
        if mx:
            sb[rows].copy_(as_tensor(scale))
    return _expected_output(args, rank, rank_size, decoded_b)


def _check_output(out, expected, args):
    exact = args.k <= (2**20 if args.format == "bf16" else 2**16)
    rows = max(1, CHECK_BLOCK_ELEMENTS // args.n)
    passed, max_error = True, 0.0
    for first in range(0, args.m, rows):
        block = slice(first, first + rows)
        actual = out[block].cpu().float().numpy()
        reference = expected[block]
        if exact:
            passed &= np.array_equal(actual, reference)
        else:
            passed &= np.allclose(actual, reference, rtol=1 / 128, atol=1 / 16)
        max_error = np.maximum(max_error, np.abs(actual - reference).max())
    return passed, max_error


def measure_and_verify(args, rank, rank_size, inter_node, launch, ctrl, rx, rx_sa, out, expected) -> int:
    """校验最后一轮的输出和窗口进度，按需统计内核耗时。"""
    import shmem
    import torch
    import torch.distributed as dist

    warmup, iterations = (args.warmup, args.iterations) if args.benchmark else (0, 1)
    launches = warmup + iterations
    stream = torch.npu.current_stream()
    rendezvous = dist.barrier if inter_node else shmem.aclshmem_barrier_all
    if args.benchmark:
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        samples_us = []

    windows = (args.m + args.window_rows - 1) // args.window_rows
    previous_end = 0
    for i in range(launches):
        base_ticket = previous_end if previous_end + windows <= UINT32_MAX else 0
        previous_end = base_ticket + windows
        last = i == launches - 1
        # 清空接收槽或重置计数器前，等所有 rank 完成上一轮。
        if i and (base_ticket == 0 or last):
            rendezvous()
        if base_ticket == 0:
            ctrl.zero_()
        if last:
            rx.zero_()
            if args.format == "mxfp8":
                rx_sa.zero_()
            out.fill_(float("nan"))
        if base_ticket == 0 or last:
            torch.npu.synchronize()

        rendezvous()
        if args.benchmark:
            begin.record(stream)
        launch(base_ticket, stream)
        if args.benchmark:
            end.record(stream)
            end.synchronize()
            if i >= warmup:
                samples_us.append(begin.elapsed_time(end) * 1_000)
        else:
            torch.npu.synchronize()

    dist.barrier()
    matches, max_error = _check_output(out, expected, args)
    frontier, free = (v & UINT32_MAX for v in ctrl[2 * rank_size : 2 * rank_size + 2].cpu()[:, 0].tolist())
    passed = frontier == free == previous_end and matches
    print(
        f"rank={rank} iteration={launches} format={args.format} output={tuple(out.shape)} "
        f"base_ticket={base_ticket} frontier={frontier} free={free} windows={windows} "
        f"passed={passed} max_abs_error={max_error:g}",
        flush=True,
    )
    verdict = torch.tensor(int(passed), dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
    if not verdict.item():
        return 1
    if not args.benchmark:
        return 0

    # 每轮取最慢 rank 的耗时，再统计平均值和分位数。
    fused_times_us = torch.tensor(samples_us, dtype=torch.float64)
    dist.all_reduce(fused_times_us, op=dist.ReduceOp.MAX)
    if not torch.isfinite(fused_times_us).all() or (fused_times_us <= 0).any():
        raise RuntimeError("Invalid NPU event timing")
    if rank == 0:
        mean_us = fused_times_us.mean().item()
        local_k = args.k // rank_size
        row_bytes = 2 * local_k if args.format == "bf16" else local_k + local_k // SCALE_GROUP
        peer_bytes = args.m * row_bytes
        remote_bytes_per_rank = peer_bytes * (rank_size - 1)
        print(
            f"benchmark format={args.format} rank_size={rank_size} m={args.m} n={args.n} k={args.k} "
            f"warmup={warmup} iterations={iterations} peer_bytes={peer_bytes} "
            f"remote_bytes_per_rank={remote_bytes_per_rank} fused_mean_us={mean_us:.3f} "
            f"fused_p95_us={fused_times_us.quantile(0.95).item():.3f} "
            f"effective_GBps_per_rank={remote_bytes_per_rank / (mean_us * 1_000):.6f}",
            flush=True,
        )
    return 0


def run(args) -> int:
    import shmem
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, rank_size, device, local_size = (
        int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
    )
    if local_size < 1 or rank % local_size != device:
        raise ValueError("torchrun ranks must be numbered consecutively within each node")
    inter_node = local_size < rank_size
    cache = args.cache_dir.expanduser().resolve()
    if inter_node:
        cache /= f"node-{rank // local_size}"

    # 让 SHMEM 位码预编译和内核编译使用同一缓存目录。
    with patch.dict(os.environ, CATLASS_DSL_CACHE_DIR=str(cache)):
        if "catccos" in sys.modules and os.getenv("ASCEND_HOME_PATH"):
            from catccos import _bc_compile

            _bc_compile.autobuild_on_import()

        from catccos import tla_dist
        from catlass import bc_compile, tla
        from common.comm.tile.hierarchical_ready import MAX_AIC_COUNT
        from common.dgemm.kernel.alltoall_matmul import alltoall_matmul
        from common.shmem_utils import check_shmem, init_shmem, shmem_ip_port, validate_udma_routes

    tiling = _tiling(args, rank_size, local_size)
    mx = tiling.use_mx
    rdma = 0 < tiling.group_size < rank_size

    torch.npu.set_device(device)
    props = torch.npu.get_device_properties(device)
    cube_count = int(props.cube_core_num)
    if cube_count > MAX_AIC_COUNT:
        raise ValueError(f"Done buffer supports up to {MAX_AIC_COUNT} AICs, got {cube_count}")
    if min(int(props.vector_core_num), 2 * cube_count) < rank_size + 1:
        raise ValueError(f"{rank_size} ranks require at least {rank_size + 1} AIVs in the MIX launch")

    # 根据收发槽和控制区的大小规划对称内存。
    specs = _tensor_specs(args, rank_size, tiling.group_size)
    symmetric_indices = [4, 5, 7] if mx else [4, 7]
    if rdma:
        symmetric_indices.extend([8, 9] if mx else [8])
    used = sum(int(np.prod(specs[i][1])) * (specs[i][0].width // 8) for i in symmetric_indices)
    page = 2 << 20
    heap_bytes = (used + (64 << 20) + page - 1) // page * page

    with ExitStack() as cleanup:
        dist.init_process_group("gloo")
        cleanup.callback(dist.destroy_process_group)
        ip_port = shmem_ip_port(inter_node, args.shmem_port)
        init_shmem(shmem, dist, rank, rank_size, heap_bytes, tiling.group_size, ip_port)
        cleanup.callback(lambda: check_shmem(shmem.aclshmem_finalize(), "SHMEM finalize"))
        validate_udma_routes(shmem, dist, rank, rank_size, tiling.group_size)

        def symmetric(index, dtype):
            tensor = shmem.aclshmem_create_tensor(specs[index][1], dtype=dtype, device_id=device)
            cleanup.callback(shmem.aclshmem_free_tensor, tensor)
            return tensor

        payload_dtype = torch.int8 if mx else torch.bfloat16
        rx = symmetric(4, payload_dtype)
        dummy = torch.empty((1, 1), device=rx.device, dtype=torch.bfloat16)
        rx_sa = symmetric(5, torch.int8) if mx else dummy
        ctrl = symmetric(7, torch.int32)
        tx = symmetric(8, payload_dtype) if rdma else dummy
        tx_sa = symmetric(9, torch.int8) if rdma and mx else dummy

        a = torch.empty(specs[0][1], device=rx.device, dtype=payload_dtype)
        sa = torch.empty(specs[2][1], device=rx.device, dtype=torch.int8) if mx else dummy
        out = torch.empty(specs[6][1], device=rx.device, dtype=torch.bfloat16)
        b = torch.empty((args.n, args.k), device=rx.device, dtype=payload_dtype)
        sb = torch.empty((args.n, args.k // SCALE_GROUP), device=rx.device, dtype=torch.int8) if mx else dummy
        expected = _prepare_inputs(args, rank, rank_size, a, b, sa, sb)

        buffers = (a, b, sa, sb, rx, rx_sa, out, ctrl, tx, tx_sa)
        tensors = tuple(
            tla.from_dlpack(buf, element_type=dtype, origin_shape=shape, layout_tag=tag).mark_layout_dynamic()
            for buf, (dtype, shape, tag) in zip(buffers, specs)
        )
        runtime_args = (*tensors, tla.Int32(rank))
        compile_args = (*runtime_args, tla.Int64(0), rank_size, args.window_rows, args.ring_slots, tiling)

        # 每个节点由 0 号卡先编译，其余卡再复用缓存。
        force = "1" if device == 0 and args.force_recompile else "0"
        for active in (device == 0, device != 0):
            error = None
            if active:
                try:
                    with patch.dict(os.environ, CATLASS_DSL_CACHE_DIR=str(cache), CATLASS_DSL_FORCE_RECOMPILE=force):
                        bc_compile.init()
                        artifact = tla_dist.compile(alltoall_matmul, *compile_args)
                except Exception as exc:
                    error = exc

            # 任一 rank 编译失败时，所有 rank 一起退出。
            errors = [None] * rank_size
            message = f"rank {rank}: {type(error).__name__}: {error}" if error is not None else None
            dist.all_gather_object(errors, message)
            if any(errors):
                raise RuntimeError("Kernel compilation failed:\n" + "\n".join(filter(None, errors))) from error

        def launch(base_ticket, stream):
            artifact(*runtime_args, tla.Int64(base_ticket), tiling, block_num=cube_count, stream=stream.npu_stream)

        result = measure_and_verify(args, rank, rank_size, inter_node, launch, ctrl, rx, rx_sa, out, expected)
        runtime_args = ()
        del compile_args, tensors
        return result


def main() -> int:
    args = _parser().parse_args()
    if args.dump_tlair:
        print(dump_tlair(args))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
