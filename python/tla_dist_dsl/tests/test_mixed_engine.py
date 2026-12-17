# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""UDMA | MTE 混合初始化。在同一对称堆检查 UDMA 路由、MTE 直接寻址和环形收发。

torchrun --standalone --nproc-per-node=4 test_mixed_engine.py
"""

import os
from contextlib import ExitStack


def test_mixed_engine():
    if "LOCAL_RANK" not in os.environ:
        import pytest

        pytest.skip("launch with torchrun on one Ascend 950 node")

    import shmem
    import shmem.core
    import torch
    import torch.distributed as dist

    rank, size = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if size != int(os.environ["LOCAL_WORLD_SIZE"]) or size < 2:
        raise ValueError("launch at least two ranks on one node")
    torch.npu.set_device(rank)
    with ExitStack() as stack:
        dist.init_process_group("gloo")
        stack.callback(dist.destroy_process_group)
        if shmem.set_conf_store_tls(False, ""):
            raise RuntimeError("set_conf_store_tls failed")
        uid = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        attr = shmem.InitAttr()
        if shmem.aclshmemx_set_attr_uniqueid_args(rank, size, 64 << 20, shmem.UniqueId.from_bytes(uid[0]), attr):
            raise RuntimeError("set UID failed")
        engine = shmem.OpEngineType
        attr.option_attr.data_op_engine_type = engine(int(engine.UDMA) | int(engine.MTE))
        shmem.core.init_attr(attr, shmem.InitMode.UNIQUEID)
        release = stack.enter_context(ExitStack())
        release.callback(shmem.core.finalize)

        buf = shmem.aclshmem_create_tensor((3, 64), device_id=rank)
        release.callback(shmem.aclshmem_free_tensor, buf)
        src, dst, back = buf
        buf.fill_(-1)
        src.fill_(rank)
        torch.npu.synchronize()
        shmem.aclshmem_barrier_all()
        # PUT 到下一张卡，再 GET 回本卡。同步 RMA 的具体传输路径由 SHMEM 选择。
        peer = (rank + 1) % size
        shmem.aclshmem_putmem(dst.data_ptr(), src.data_ptr(), src.nbytes, peer)
        shmem.aclshmem_barrier_all()
        shmem.aclshmem_getmem(back.data_ptr(), dst.data_ptr(), dst.nbytes, peer)
        shmem.aclshmem_barrier_all()
        missing = []
        for peer in range(size):
            if peer == rank:
                continue
            status, _ = shmem.aclshmemx_get_qp_net_layer(engine.UDMA, peer, 0)
            if status or not shmem.aclshmem_ptr(dst.data_ptr(), peer):
                missing.append(peer)
        received, returned = dst.cpu(), back.cpu()
        release.close()
        if missing:
            raise RuntimeError(f"missing UDMA route or MTE mapping for peers {missing}")
        torch.testing.assert_close(received, torch.full_like(received, (rank - 1) % size))
        torch.testing.assert_close(returned, torch.full_like(returned, rank))
        dist.barrier()
    if rank == 0:
        print(f"PASS mixed_engine UDMA | MTE, ranks={size}")


if __name__ == "__main__":
    test_mixed_engine()
