# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend950 QuantMatmul -> column-sliced AllToAll with the TLA DSL."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

# CATLASS and CATCCOS build bitcode on import. Select the same per-node
# directory for that bitcode and the kernel compiled later by torchrun workers.
if __name__ == "__main__" and "--dump-tlair" not in sys.argv[1:]:
    _ranks_per_node = int(os.getenv("LOCAL_WORLD_SIZE", "0"))
    if 0 < _ranks_per_node < int(os.getenv("WORLD_SIZE", "0")):
        _node_id = int(os.environ["RANK"]) // _ranks_per_node
        _cache_root = os.getenv("CATLASS_DSL_CACHE_DIR")
        if not _cache_root:
            _cache_root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "catlass"
        os.environ["CATLASS_DSL_CACHE_DIR"] = str(Path(_cache_root).expanduser() / f"node-{_node_id}")

from catlass import tla
from catlass.core_api import _remap_tensor_like_prefix_fields_for_layout_trees, _resolve_arch_layout_tag

from catccos import tla_dist

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import WORKSPACE_STAGES, TilingParams
from common.comm.tile.hierarchical_ready import READY_STRIDE
from common.dgemm.kernel.quant_matmul_alltoall import quant_matmul_alltoall
from common.dgemm.tile.mx_copy import SCALE_GROUP
from common.shmem_utils import check_shmem, init_shmem, resolve_group_size, shmem_ip_port, validate_udma_routes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=385)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--format", choices=("mxfp8", "mxfp4", "bf16"), default="mxfp8")
    parser.add_argument(
        "--comm-interval",
        "--row-tiles-per-round",
        type=int,
        default=None,
        help="M tiles per TX stage; defaults to clamp(ceil(M/256), 1, 32), the C++ commInterval heuristic",
    )
    parser.add_argument("--rank-size", type=int, default=2, help="Rank count for compile-only mode")
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="Use hierarchical transport with this many node-local ranks; 0 selects single-node MTE",
    )
    parser.add_argument(
        "--shmem-port", type=int, help="SHMEM TCP bootstrap port on MASTER_ADDR (multi-node default: 8788)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dump-tlair", action="store_true")
    mode.add_argument("--benchmark", action="store_true", help="Measure fused latency and effective AllToAll bandwidth")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed launches in benchmark mode")
    parser.add_argument("--iterations", type=int, default=50, help="Timed launches in benchmark mode")
    parser.add_argument("--force-recompile", action="store_true")
    return parser


AUTO_COMM_INTERVAL_MAX = 32


def _resolve_comm_interval(args) -> int:
    """Pick the round height from M, as the C++ example does for commInterval.

    H = interval * M0 with interval = clamp(ceil(M / 256), 1, 32), so a large M
    keeps two rounds instead of paying the stage-reuse wait, the per-peer
    production publish and the AIV barrier once per 256 rows.
    """
    if args.comm_interval is None:
        return min(AUTO_COMM_INTERVAL_MAX, max(1, (args.m + 255) // 256))
    return args.comm_interval


def _tiling(args, rank_size, ranks_per_node=None):
    group_size = resolve_group_size(args.group_size, rank_size, ranks_per_node)
    tiling = TilingParams(
        l1_tk=512 if args.format == "mxfp4" else TilingParams.l1_tk,
        l0_tk=TilingParams.l0_tk if args.format == "bf16" else 128,
        use_mx=args.format != "bf16",
        group_size=group_size,
    )
    if not 2 <= rank_size <= 32:
        raise ValueError("rank size must be in [2, 32]")
    if min(args.m, args.n, args.k) <= 0 or not 1 <= _resolve_comm_interval(args) <= 64:
        raise ValueError("M, N and K must be positive; comm_interval must be in [1, 64]")
    if args.n % (rank_size * 128) or args.k % 128:
        raise ValueError("N/world size and K must be multiples of 128")
    return tiling


def _tensor_specs(args, rank_size, tiling):
    operand_dtype = {"mxfp8": tla.Float8E4M3FN, "mxfp4": tla.Float4E2M1, "bf16": tla.BFloat16}[args.format]
    scale_groups = args.k // SCALE_GROUP
    scale_a = (tla.Float8E8M0, (args.m, scale_groups), tla.arch.RowMajorMxScaleA)
    scale_b = (tla.Float8E8M0, (scale_groups, args.n), tla.arch.ColMajorMxScaleB)
    if not tiling.use_mx:
        # Unused arguments keep the same kernel ABI in the BF16 specialization.
        scale_a = scale_b = (tla.BFloat16, (1, 1), tla.arch.RowMajor)
    # Flatten [stage, peer, row, shard column] to a row-major SHMEM tensor.
    h = _resolve_comm_interval(args) * tiling.l1_tm
    q = args.n // rank_size
    return (
        (operand_dtype, (args.m, args.k), tla.arch.RowMajor),
        (operand_dtype, (args.k, args.n), tla.arch.ColumnMajor),
        scale_a,
        scale_b,
        (tla.BFloat16, (WORKSPACE_STAGES * rank_size * h, q), tla.arch.RowMajor),
        (tla.BFloat16, (rank_size * args.m, q), tla.arch.RowMajor),
        (tla.Int32, (WORKSPACE_STAGES * rank_size if tiling.group_size else 1, READY_STRIDE), tla.arch.RowMajor),
        (tla.Int32, (2 * rank_size if tiling.group_size else 1, READY_STRIDE), tla.arch.RowMajor),
    )


def _fake_tensor(dtype, shape, tag):
    token = _resolve_arch_layout_tag(tag, for_op="quant_matmul_alltoall")
    layout = _remap_tensor_like_prefix_fields_for_layout_trees(
        shape, dtype.dtype, token, linear_stride_alignment_bytes=1 if dtype.width < 8 else None
    )
    return tla.make_fake_tensor(
        dtype, layout.shape, layout.stride, origin_shape=shape, coord=(0, 0), layout_tag=tag
    ).mark_layout_dynamic()


def dump_tlair(args=None) -> str:
    args = args if args is not None else _parser().parse_args([])
    tiling = _tiling(args, args.rank_size)
    tensors = tuple(_fake_tensor(*spec) for spec in _tensor_specs(args, args.rank_size, tiling))
    return quant_matmul_alltoall.dump_mlir(type_args=(*tensors, tla.Int32(0), tla.Int32(1), args.rank_size, tiling))


def _prepare_operand(torch, rows, k, seed, fmt):
    """Return physical K-contiguous payload, scales and decoded FP32 input."""
    rng = torch.Generator().manual_seed(seed)
    matrix = torch.rand((rows, k), generator=rng) * 2 - 1
    group_exp = torch.randint(-2, 3, (rows, k // SCALE_GROUP, 1), generator=rng)
    matrix = (matrix.view(rows, k // SCALE_GROUP, SCALE_GROUP) * torch.exp2(group_exp.float())).reshape(rows, k)
    if fmt == "bf16":
        data = matrix.to(torch.bfloat16)
        return data, torch.zeros((1, 1), dtype=torch.bfloat16), data.float()

    blocks = matrix.reshape(rows, k // SCALE_GROUP, SCALE_GROUP)
    # Use different powers of two per block, so the golden checks scale DMA
    # as well as the input payload and the destination rank mapping.
    max_exp = 8 if fmt == "mxfp8" else 2
    exponent = torch.floor(torch.log2(blocks.abs().amax(dim=-1).clamp_min(1e-30))) - max_exp
    exponent = exponent.clamp(-127, 127)
    scale = torch.exp2(exponent)
    values = blocks / scale.unsqueeze(-1)
    if fmt == "mxfp8":
        payload = values.clamp(-448, 448).to(torch.float8_e4m3fn)
        decoded = payload.float()
        data = payload.reshape(rows, k).contiguous().view(torch.int8)
    else:
        magnitude = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        lut = torch.cat((magnitude, -magnitude))
        indices = (values.unsqueeze(-1) - lut).abs().argmin(dim=-1)
        decoded = lut[indices]
        pairs = indices.reshape(rows, k // 2, 2)
        data = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.int8)
    return data, (exponent + 127).to(torch.int8), (decoded * scale.unsqueeze(-1)).reshape(rows, k)


def measure_and_verify(args, rank, rank_size, inter_node, launch, output, ref_a, ref_b):
    """Time complete launches on the current stream and verify every rank against the decoded inputs."""
    import shmem
    import torch
    import torch.distributed as dist

    torch.npu.synchronize()
    rendezvous = dist.barrier if inter_node else shmem.aclshmem_barrier_all
    fused_times_us = None
    if args.benchmark:
        stream = torch.npu.current_stream()
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        samples_us = []
        for iteration in range(args.warmup + args.iterations):
            rendezvous()
            begin.record(stream)
            launch(iteration + 1, stream)
            end.record(stream)
            end.synchronize()
            if iteration >= args.warmup:
                samples_us.append(begin.elapsed_time(end) * 1_000)
        fused_times_us = torch.tensor(samples_us, dtype=torch.float64)
        dist.all_reduce(fused_times_us, op=dist.ReduceOp.MAX)
    else:
        rendezvous()
        launch(1, torch.npu.current_stream())
        torch.npu.synchronize()
    if inter_node:
        # All local kernels/QPs must finish before any rank reads its received output.
        dist.barrier()
    q = args.n // rank_size
    all_a = [torch.empty_like(ref_a) for _ in range(rank_size)]
    dist.all_gather(all_a, ref_a)
    local_weight = ref_b[rank * q : (rank + 1) * q].T
    expected = torch.cat([source @ local_weight for source in all_a]).to(torch.bfloat16).float()
    actual = output.cpu().float()
    passed = bool(torch.allclose(actual, expected, rtol=1 / 64, atol=1 / 16))
    error = float((actual - expected).abs().max())
    print(
        f"rank={rank} format={args.format} output={tuple(output.shape)} passed={passed} max_abs_error={error:g}",
        flush=True,
    )
    failures = torch.tensor(int(not passed), dtype=torch.int32)
    dist.all_reduce(failures)
    if failures.item():
        return 1
    if fused_times_us is not None and rank == 0:
        mean_us = fused_times_us.mean().item()
        if not 0 < mean_us < float("inf"):
            raise RuntimeError(f"Invalid NPU event timing: {mean_us} us")
        peer_bytes = args.m * q * output.element_size()
        remote_bytes_per_rank = peer_bytes * (rank_size - 1)
        effective_gb_per_sec = remote_bytes_per_rank / (mean_us * 1_000)
        print(
            f"benchmark format={args.format} rank_size={rank_size} m={args.m} n={args.n} k={args.k} "
            f"warmup={args.warmup} iterations={args.iterations} peer_bytes={peer_bytes} "
            f"remote_bytes_per_rank={remote_bytes_per_rank} fused_mean_us={mean_us:.3f} "
            f"fused_p95_us={fused_times_us.quantile(0.95).item():.3f} "
            f"effective_GBps_per_rank={effective_gb_per_sec:.6f}",
            flush=True,
        )
    return 0


def run(args) -> int:
    if args.benchmark and (args.warmup < 1 or args.iterations < 1):
        raise ValueError("--benchmark requires positive --warmup and --iterations")

    import shmem
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, rank_size, device = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    ranks_per_node = int(os.environ["LOCAL_WORLD_SIZE"])
    if ranks_per_node < 1 or rank % ranks_per_node != device:
        raise ValueError("hierarchical AllToAll requires node-major torchrun ranks")
    tiling = _tiling(args, rank_size, ranks_per_node)
    inter_node = ranks_per_node < rank_size
    specs = _tensor_specs(args, rank_size, tiling)
    a, sa, ref_a = _prepare_operand(torch, args.m, args.k, rank + 1, args.format)
    # Weight uses the same seed across ranks and is physically ColumnMajor (N x K).
    b, sb, ref_b = _prepare_operand(torch, args.n, args.k, 3_141, args.format)
    torch.npu.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("gloo")  # torchrun supplies RANK and WORLD_SIZE.
    cleanup = ExitStack()
    inputs = ()
    kernel_args = ()
    buffers = ()
    ip_port = shmem_ip_port(inter_node, args.shmem_port)
    symmetric_specs = specs[4:6]  # TX and output; readiness counters live in local GM.
    heap = 2 * sum(rows * columns for _, (rows, columns), _ in symmetric_specs) + (64 << 20)
    if tiling.group_size:
        heap += 4 * specs[7][1][0] * READY_STRIDE
    heap = (heap + (2 << 20) - 1) // (2 << 20) * (2 << 20)
    init_shmem(shmem, dist, rank, rank_size, heap, tiling.group_size, ip_port)
    cleanup.callback(lambda: check_shmem(shmem.aclshmem_finalize(), "SHMEM finalize"))
    validate_udma_routes(shmem, dist, rank, rank_size, tiling.group_size)
    symmetric = []
    for _, shape, _ in symmetric_specs:
        tensor = shmem.aclshmem_create_tensor(shape, dtype=torch.bfloat16, device_id=device)
        cleanup.callback(shmem.aclshmem_free_tensor, tensor)
        symmetric.append(tensor)
    tx, output = symmetric
    peer_counts = torch.zeros(specs[6][1], dtype=torch.int32, device=tx.device)
    if tiling.group_size:
        ready = shmem.aclshmem_create_tensor(specs[7][1], dtype=torch.int32, device_id=device)
        cleanup.callback(shmem.aclshmem_free_tensor, ready)
        ready.zero_()
    else:
        ready = torch.empty(specs[7][1], dtype=torch.int32, device=tx.device)
    buffers = (a.npu(), b.npu(), sa.npu(), sb.npu(), tx, output, peer_counts, ready)
    inputs = tuple(
        tla.from_dlpack(buffer, layout_tag=tag, origin_shape=shape, element_type=dtype).mark_layout_dynamic()
        for buffer, (dtype, shape, tag) in zip(buffers, specs)
    )
    kernel_args = (*inputs, tla.Int32(rank))

    def compile_kernel():
        return tla_dist.compile(quant_matmul_alltoall, *kernel_args, tla.Int32(1), rank_size, tiling)

    with patch.dict(
        os.environ,
        CATLASS_DSL_FORCE_RECOMPILE="1" if device == 0 and args.force_recompile else "0",
    ):
        # Compile on the first device of each node before the others reuse its cache.
        if device == 0:
            artifact = compile_kernel()
        dist.barrier()
        if device != 0:
            artifact = compile_kernel()

    aicore_num = int(torch.npu.get_device_properties(device).cube_core_num)

    def launch(epoch, stream):
        artifact(*kernel_args, tla.Int32(epoch), tiling, block_num=aicore_num, stream=stream.npu_stream)

    result = measure_and_verify(args, rank, rank_size, inter_node, launch, output, ref_a, ref_b)
    kernel_args = ()
    del inputs, buffers
    cleanup.close()
    dist.destroy_process_group()

    return result


def main() -> int:
    args = _parser().parse_args()
    if args.dump_tlair:
        print(dump_tlair(args))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
