# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 单机 Dispatch / Combine。一个 Kernel 完成收发和计算，支持单缓冲串行和双缓冲流水。

在 python/tla_dist_dsl 目录下运行双卡测试。
sample=examples/dsl_features/dispatch_combine_pipeline.py
python3 "$sample" --world-size 2 --tokens 16387
python3 "$sample" --world-size 2 --tokens 8192 --benchmark --warmup 5 --iterations 50
"""

import argparse
import csv
import shutil
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from catccos import tla_dist  # isort: skip
from catlass import tla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.comm.tile.remote_copy import put_mte_tile
from common.shmem_utils import check_shmem, init_shmem

ROWS, HIDDEN = 4096, 256
TILE_ROWS = 16
ELEMENT_BYTES = tla.Float32.width // 8
ROW_BYTES = HIDDEN * ELEMENT_BYTES
VECTOR_BYTES = tla.arch.get_vec_len_in_bytes()
VECTOR_ELEMENTS = VECTOR_BYTES // ELEMENT_BYTES
WORKSPACE_STAGES = 2
MODES = {"serial": 1, "pipeline": WORKSPACE_STAGES}


# Device 侧，SIMT 按 token 行号分配专家，Combine 回收后按原顺序写回。
@tla.jit
def simt_reorder(src, dst, coreIdx, coreNum, rankSize: tla.Constexpr[int], pack: tla.Constexpr[bool]):
    with tla.vec.func(mode="simt", thread_block_dim=HIDDEN):
        col, _, _ = tla.arch.thread_idx()
        for row in tla.range(coreIdx, ROWS, coreNum):
            packed = (row % rankSize) * (ROWS // rankSize) + row // rankSize
            if tla.const_expr(pack):
                dst[packed, col] = src[row, col]
            else:
                dst[row, col] = src[packed, col]


# Device 侧，MTE PUT 把分片发给专家，MTE GET 从相同位置取回计算结果。
@tla.jit
def remote_copy(
    tx, rx, rows, coreIdx, coreNum, rankIdx, rankSize: tla.Constexpr[int], mte, dispatch: tla.Constexpr[bool]
):
    shard = ROWS // rankSize
    scratch, done = mte
    for tile in tla.range(coreIdx, ROWS // TILE_ROWS, coreNum):
        start = tile * TILE_ROWS
        peer, offset = start // shard, start % shard
        valid = (rows + rankSize - 1 - peer) // rankSize - offset
        if valid > 0:
            shape = tla.make_shape(min(valid, TILE_ROWS), HIDDEN)
            # 槽内按元素坐标截取有效行，get_tile 会保留父视图的槽偏移。
            local = tla.make_coord(start, 0)
            remote = tla.make_coord(rankIdx * shard + offset, 0)
            if tla.const_expr(dispatch):
                put_mte_tile(tla.get_tile(rx, remote, shape), tla.get_tile(tx, local, shape), peer, scratch, done)
            else:
                src = tla.get_tile(tx, remote, shape)
                ub = tla.make_tensor_like(scratch, src, tla.arch.RowMajor)
                params = tla_dist.params.MTERemoteCopyParams(ub_workspace=ub, event_id=0)
                tla_dist.get_nbi(tla.get_tile(rx, local, shape), src, peer, params)
                # MTE3 写回后，本核才能复用这块 UB。
                tla.set_flag(done)
                tla.wait_flag(done)


# Device 侧，Vector 加法模拟专家计算，偏置包含专家编号和接收行号。
@tla.jit
def vector_add(src, bias, dst, coreIdx, coreNum):
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    computed = tla.flag("computed", tla.pipes.VECTOR, tla.pipes.MTE3)
    stored = tla.flag("stored", tla.pipes.MTE3, tla.pipes.MTE2)
    size = TILE_ROWS * HIDDEN
    x = tla.allocate(size, tla.Float32, tla.AddressSpace.ub, VECTOR_BYTES)
    b = tla.allocate(size, tla.Float32, tla.AddressSpace.ub, VECTOR_BYTES)
    y = tla.allocate(size, tla.Float32, tla.AddressSpace.ub, VECTOR_BYTES)
    for tile in tla.range(coreIdx, ROWS // TILE_ROWS, coreNum):
        shape, coord = tla.make_shape(TILE_ROWS, HIDDEN), tla.make_coord(tile, 0)
        data = tla.tile_view(src, shape, coord)
        x_ub = tla.make_tensor_like(x, data, tla.arch.RowMajor)
        b_ub = tla.make_tensor_like(b, data, tla.arch.RowMajor)
        y_ub = tla.make_tensor_like(y, data, tla.arch.RowMajor)
        tla.copy(x_ub, data)
        tla.copy(b_ub, tla.tile_view(bias, shape, coord))
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            vectorsPerRow = HIDDEN // VECTOR_ELEMENTS
            for i in tla.range(0, size // VECTOR_ELEMENTS, 1):
                reg = tla.make_shape(1, VECTOR_ELEMENTS)
                offset = tla.make_coord(i // vectorsPerRow, i % vectorsPerRow)
                value = tla.tile_view(x_ub, reg, offset).load() + tla.tile_view(b_ub, reg, offset).load()
                tla.tile_view(y_ub, reg, offset).store(value)
        tla.set_flag(computed)
        tla.wait_flag(computed)
        tla.copy(tla.tile_view(dst, shape, coord), y_ub)
        tla.set_flag(stored)
        tla.wait_flag(stored)


@tla.kernel
def dispatch_combine(
    src: tla.Tensor,
    bias: tla.Tensor,
    dst: tla.Tensor,
    tx: tla.Tensor,
    rx: tla.Tensor,
    tokens: tla.Int32,
    rankIdx: tla.Int32,
    rankSize: tla.Constexpr[int],
    stages: tla.Constexpr[int],
):
    scratch = tla.allocate(TILE_ROWS * HIDDEN, tla.Float32, tla.AddressSpace.ub, VECTOR_BYTES)
    done = tla.flag("copy_done", tla.pipes.MTE3, tla.pipes.MTE2, id=0)
    mte = scratch, done
    # Device 侧切换收发槽。双缓冲时两组 AIV 同步推进，第二个槽晚一步开始。
    # 槽 0    打包    PUT    计算    GET    还原     -
    # 槽 1      -    打包    PUT    计算    GET    还原
    with tla.vector():
        aivIdx = tla.arch.block_idx()
        coreNum = tla.arch.block_num() // stages
        groupIdx, coreIdx = aivIdx // coreNum, aivIdx % coreNum
        commLoops = tla.ceil_div(tokens, ROWS)
        blockShape = tla.make_shape(ROWS, HIDDEN)
        for first in tla.range(0, commLoops, stages):
            count = min(commLoops - first, stages)
            for step in tla.range(0, count + 4, 1):
                # 双缓冲时，组 0 打包、计算和还原，组 1 收发，交替使用两个槽。
                stageIdx = (step + groupIdx) % stages
                commIdx = first + stageIdx
                phase = step - stageIdx
                if stageIdx < count:
                    stageCoord = tla.make_coord(stageIdx, 0)
                    blockCoord = tla.make_coord(commIdx, 0)
                    txBlock = tla.tile_view(tx, blockShape, stageCoord)
                    rxBlock = tla.tile_view(rx, blockShape, stageCoord)
                    rows = min(tokens - commIdx * ROWS, ROWS)
                    if phase == 0:
                        srcBlock = tla.tile_view(src, blockShape, blockCoord)
                        simt_reorder(srcBlock, txBlock, coreIdx, coreNum, rankSize, True)
                    elif phase == 1:
                        remote_copy(txBlock, rxBlock, rows, coreIdx, coreNum, rankIdx, rankSize, mte, True)
                    elif phase == 2:
                        vector_add(rxBlock, bias, txBlock, coreIdx, coreNum)
                    elif phase == 3:
                        remote_copy(txBlock, rxBlock, rows, coreIdx, coreNum, rankIdx, rankSize, mte, False)
                    elif phase == 4:
                        dstBlock = tla.tile_view(dst, blockShape, blockCoord)
                        simt_reorder(rxBlock, dstBlock, coreIdx, coreNum, rankSize, False)
                # 各 AIV 先排空本核流水，再与所有 rank 会合，才能消费结果或复用槽位。
                tla.pipe_barrier(tla.pipes.ALL)
                tla_dist.sync_all("mte")


# Host 侧只配置流水级数、准备数据和对称收发区。每次迭代在当前流下发一次 Kernel。
def run_case(args, rank, stages):
    import shmem
    import torch
    import torch.distributed as dist

    ranks = args.world_size
    rows = tla.ceil_div(args.tokens, ROWS) * ROWS
    data = np.arange(rows * HIDDEN, dtype=np.float32).reshape(-1, HIDDEN) + rank * ROWS
    src = torch.from_numpy(data).npu()
    dst = torch.empty_like(src)
    bias = (torch.arange(ROWS, dtype=torch.float32) + rank * ROWS + 1).view(-1, 1).expand(-1, HIDDEN).contiguous().npu()
    # 两种模式下发相同的 AIV 总数，双缓冲由 Kernel 分成计算组和通信组。
    blocks = int(torch.npu.get_device_properties(rank).vector_core_num)
    stream = torch.npu.current_stream()
    with ExitStack() as stack:
        buffers = [src, bias, dst]
        # 各 rank 按相同顺序申请 tx、rx，空分片和尾块的填充区初始化为零。
        for _ in range(2):
            buf = shmem.aclshmem_create_tensor((stages * ROWS, HIDDEN), dtype=torch.float32, device_id=rank)
            stack.callback(shmem.aclshmem_free_tensor, buf)
            buffers.append(buf.zero_())
        tensors = tuple(tla.from_dlpack(buf, layout_tag=tla.arch.RowMajor) for buf in buffers)
        inputs = (*tensors, tla.Int32(args.tokens), tla.Int32(rank))
        if rank == 0:
            kernel = tla_dist.compile(dispatch_combine, *inputs, ranks, stages)
        dist.barrier()
        if rank != 0:
            kernel = tla_dist.compile(dispatch_combine, *inputs, ranks, stages)
        for _ in range(args.warmup + args.iterations):
            dst.fill_(float("nan"))
            # 各卡完成输出区填充后在 Host 会合，msprof 仅统计下方融合 Kernel。
            stream.synchronize()
            dist.barrier()
            kernel(*inputs, block_num=blocks, stream=stream.npu_stream)
            stream.synchronize()

    row = np.arange(args.tokens) % ROWS
    expected_bias = (row % ranks) * ROWS + rank * (ROWS // ranks) + row // ranks + 1
    expected = data[: args.tokens] + expected_bias.astype(np.float32)[:, None]
    np.testing.assert_array_equal(dst[: args.tokens].cpu().numpy(), expected)


def run_rank(rank, args):
    import shmem
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    # 单机场景，启动器将本地进程编号作为 rank，也用它选择可见设备。
    torch.npu.set_device(rank)
    with ExitStack() as stack:
        dist.init_process_group(
            "gloo", init_method=f"tcp://{args.master_addr}:{args.master_port}", rank=rank, world_size=args.world_size
        )
        stack.callback(dist.destroy_process_group)
        init_shmem(shmem, dist, rank, args.world_size, 64 << 20, 0, None)
        stack.callback(lambda: check_shmem(shmem.aclshmem_finalize(), "SHMEM finalize"))
        for mode in args.modes:
            run_case(args, rank, MODES[mode])
            dist.barrier()


def kernel_times(directory, ranks, count):
    """按设备和下发顺序收集融合 Kernel，跳过填充和同步等其他任务。"""
    devices = {}
    for path in directory.rglob("task_time_*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["kernel_name"] == "dispatch_combine":
                    tasks = devices.setdefault(row["Device_id"], [])
                    tasks.append((float(row["task_start(us)"]), float(row["task_time(us)"])))
    counts = {device: len(tasks) for device, tasks in devices.items()}
    if len(devices) != ranks or any(n != count for n in counts.values()):
        raise RuntimeError(f"Expected {count} kernels on each of {ranks} devices, got {counts} in {directory}")
    times = np.array([[us for _, us in sorted(tasks)] for tasks in devices.values()])
    if not np.all(np.isfinite(times) & (times > 0)):
        raise RuntimeError(f"Invalid msprof kernel duration in {directory}")
    return times


def benchmark(args):
    """单独启动 msprof，按串行、流水的下发顺序分别统计设备耗时。"""
    msprof = shutil.which("msprof")
    if msprof is None:
        raise RuntimeError("msprof not found. Source the CANN environment before running --benchmark.")
    root = args.output_dir.resolve() / datetime.now().strftime("dispatch_combine_%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    log = root / "run.log"
    print(f"msprof output={root}", flush=True)
    command = [
        str(Path(msprof).resolve(strict=True)),
        f"--output={root}",
        "--task-time=l0",
        "--ai-core=off",
        "--runtime-api=off",
        sys.executable,
        str(Path(__file__).resolve()),
        f"--world-size={args.world_size}",
        f"--master-addr={args.master_addr}",
        f"--master-port={args.master_port}",
        f"--mode={args.mode}",
        f"--tokens={args.tokens}",
        f"--warmup={args.warmup}",
        f"--iterations={args.iterations}",
    ]
    with log.open("w", encoding="utf-8") as file:
        result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, shell=False, check=False)
    output = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode or any(f"PASS {mode} " not in output for mode in args.modes):
        raise RuntimeError(f"msprof or output verification failed, see {log}")

    count = args.warmup + args.iterations
    times = kernel_times(root, args.world_size, count * len(args.modes))
    remote_bytes = 2 * args.tokens * ROW_BYTES * (args.world_size - 1) / args.world_size
    latency = {}
    for index, mode in enumerate(args.modes):
        # 每种模式独立剔除预热，每轮取最慢卡，再取所有有效轮次的中位数。
        samples = times[:, index * count + args.warmup : (index + 1) * count]
        us = latency[mode] = np.median(np.max(samples, axis=0))
        print(
            f"PASS {mode} ranks={args.world_size} tokens/rank={args.tokens} kernel_median_us={us:.3f} "
            f"tokens/s/rank={args.tokens * 1e6 / us:.0f} remote_GBps/rank={remote_bytes / us / 1000:.3f} "
            f"stages={MODES[mode]} symmetric_bytes={MODES[mode] * 2 * ROWS * ROW_BYTES}"
        )
    if args.mode == "both":
        print(f"serial/pipeline={latency['serial'] / latency['pipeline']:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8, 16), required=True)
    parser.add_argument("--local-world-size", type=int, help="Single node only, defaults to --world-size")
    parser.add_argument("--local-rank", type=int, help="Run this rank only, otherwise launch all local ranks")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--mode", choices=("serial", "pipeline", "both"), default="both")
    parser.add_argument("--tokens", type=int, default=4 * ROWS + 3)
    parser.add_argument("--benchmark", action="store_true", help="Measure kernel time with msprof")
    parser.add_argument("--warmup", type=int, help="Warmup launches per mode (default: 0, benchmark: 5)")
    parser.add_argument("--iterations", type=int, help="Measured launches per mode (default: 1, benchmark: 50)")
    parser.add_argument("--output-dir", type=Path, default=Path("build/msprof"))
    args = parser.parse_args()
    args.modes = tuple(MODES) if args.mode == "both" else (args.mode,)
    if args.warmup is None:
        args.warmup = 5 if args.benchmark else 0
    if args.iterations is None:
        args.iterations = 50 if args.benchmark else 1
    if not 1 <= args.tokens <= 32768 or args.warmup < 0 or not 1 <= args.iterations <= 1000:
        parser.error("use tokens in [1,32768], non-negative warmup and iterations in [1,1000]")
    if not 1 <= args.master_port <= 65535:
        parser.error("use a master port in [1,65535]")
    if args.local_world_size not in (None, args.world_size):
        parser.error("single-node execution requires --local-world-size to match --world-size")
    if args.local_rank is not None:
        if args.benchmark or not 0 <= args.local_rank < args.world_size:
            parser.error("--local-rank must be in [0, world-size) and is only for manual functional runs")
        run_rank(args.local_rank, args)
    elif args.benchmark:
        return benchmark(args)
    else:
        import torch.multiprocessing as mp

        mp.spawn(run_rank, args=(args,), nprocs=args.world_size)

    if args.local_rank in (None, 0):
        for mode in args.modes:
            print(f"PASS {mode} ranks={args.world_size} tokens/rank={args.tokens}", flush=True)


if __name__ == "__main__":
    main()
