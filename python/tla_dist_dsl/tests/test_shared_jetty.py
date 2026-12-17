# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""高吞吐 D/C。切换 shared jetty，校验多 peer 分发、回收和 SHMEM 实际分组。

torchrun --standalone --nproc-per-node=4 test_shared_jetty.py [--shared-jetty off] [--require-shared]
"""

import argparse
import os
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def test_shared_jetty(shared=True, require_shared=False):
    if "LOCAL_RANK" not in os.environ:
        import pytest

        pytest.skip("launch with torchrun on one Ascend 950 node")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, size = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if size != int(os.environ["LOCAL_WORLD_SIZE"]) or size < 3:
        raise ValueError("shared jetty needs at least two peers per rank on one node")
    torch.npu.set_device(rank)
    with ExitStack() as stack:
        dist.init_process_group("gloo")
        stack.callback(dist.destroy_process_group)
        logs = stack.enter_context(TemporaryDirectory())
        config = {"SHMEM_LOG_PATH": logs, "SHMEM_LOG_LEVEL": "INFO", "SHMEM_LOG_TO_STDOUT": "0"}
        stack.enter_context(patch.dict(os.environ, config))
        import shmem
        import shmem.core

        if shmem.set_conf_store_tls(False, ""):
            raise RuntimeError("set_conf_store_tls failed")
        uid = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        attr = shmem.InitAttr()
        if shmem.aclshmemx_set_attr_uniqueid_args(rank, size, 64 << 20, shmem.UniqueId.from_bytes(uid[0]), attr):
            raise RuntimeError("set UID failed")
        attr.option_attr.data_op_engine_type = shmem.OpEngineType.UDMA
        attr.runtime_config.udma_shared_jetty = shmem.ConfigState.ENABLED if shared else shmem.ConfigState.DISABLED
        shmem.core.init_attr(attr, shmem.InitMode.UNIQUEID)
        release = stack.enter_context(ExitStack())
        release.callback(shmem.core.finalize)

        # 按目的 rank 分发，每个专家按来源 rank 存放。保留本卡槽位，检测误写。
        buf = shmem.aclshmem_create_tensor((2, size, 64), device_id=rank)
        release.callback(shmem.aclshmem_free_tensor, buf)
        tokens, experts = buf
        data = torch.arange(size * tokens.numel(), dtype=torch.float32).reshape(size, size, -1)
        tokens.copy_(data[rank])
        experts.fill_(-1)
        peers = [peer for peer in range(size) if peer != rank]
        torch.npu.synchronize()
        shmem.aclshmem_barrier_all()
        for peer in peers:
            shmem.aclshmem_putmem(experts[rank].data_ptr(), tokens[peer].data_ptr(), tokens[peer].nbytes, peer)
        shmem.aclshmem_barrier_all()
        received = experts.to("cpu", copy=True)

        # 模拟专家处理。清空发送区后 GET，防止把原输入当作回收结果。
        experts.add_(rank + 1)
        tokens.fill_(-1)
        torch.npu.synchronize()
        shmem.aclshmem_barrier_all()
        for peer in peers:
            shmem.aclshmem_getmem(tokens[peer].data_ptr(), experts[rank].data_ptr(), tokens[peer].nbytes, peer)
        shmem.aclshmem_barrier_all()

        returned = tokens.cpu()
        release.close()

        # 打开共享开关后，只有实际分组中包含多个 peer 才能证明队列共享。
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in Path(logs).glob("aclshmem_*.log"))
        counts = re.findall(r"udma shared jetty actual group:.*?peer count = (\d+)", text)
        widths = [None] * size
        dist.all_gather_object(widths, max(map(int, counts), default=0))
        if f"udma shared jetty: enabled = {int(shared)}," not in text or not min(widths):
            raise RuntimeError(f"cannot confirm shared jetty configuration on rank {rank}: {widths}")
        if require_shared and max(widths) < 2:
            raise RuntimeError(f"no confirmed shared jetty, max peers per rank: {widths}")
        expected = data[rank] + torch.arange(1, size + 1)[:, None]
        data[rank, rank].fill_(-1)
        expected[rank].fill_(-1)
        torch.testing.assert_close(received, data[:, rank], rtol=0, atol=0)
        torch.testing.assert_close(returned, expected, rtol=0, atol=0)
        dist.barrier()
    if rank == 0:
        print(f"PASS shared_jetty={shared} dispatch/combine, max peers per rank: {widths}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-jetty", choices=("on", "off"), default="on")
    parser.add_argument("--require-shared", action="store_true")
    args = parser.parse_args()
    if args.require_shared and args.shared_jetty == "off":
        parser.error("--require-shared requires --shared-jetty on")
    test_shared_jetty(args.shared_jetty == "on", args.require_shared)
