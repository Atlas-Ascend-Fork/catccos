# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""torchrun --standalone --nproc-per-node=2 examples/comm/synchronization.py"""

import argparse
import os
from catlass import tla
from catccos import tla_dist
from catccos.tla_dist.params import SyncTransport


@tla.kernel
def synchronize(
    flag: tla.Tensor,
    counter: tla.Tensor,
    value,
    peer: tla.Int32,
    transport: tla.Constexpr[SyncTransport],
    icache: tla.Constexpr[bool] = False,
):
    ready = tla.tile_view(flag, tla.make_shape(1, 1), tla.make_coord(0, 0))
    slot = tla.tile_view(counter, tla.make_shape(1, 1), tla.make_coord(0, 0))
    with tla.vector():
        if tla.const_expr(icache):
            tla.arch.icache_prefetch(2)
        tla_dist.sync_all(transport)
        tla_dist.signal(ready, 1, peer=peer)
        tla_dist.wait_until(ready, 1)
        tla_dist.wait_until(slot, value)
        tla_dist.barrier_all(transport)


def main():
    import torch
    import torch_npu  # noqa: F401 - register the NPU backend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', choices=('auto', 'mte', 'udma', 'rdma'), default='mte')
    args = parser.parse_args()
    print(f"rank={os.environ.get('RANK', '0')} starting", flush=True)
    torch.distributed.init_process_group('gloo')
    device, rank, world = (
        int(os.environ['LOCAL_RANK']),
        torch.distributed.get_rank(),
        torch.distributed.get_world_size(),
    )
    torch.npu.set_device(device)
    tla_dist.distributed.configure_store_tls(False, '')
    uid = [tla_dist.distributed.get_unique_id() if rank == 0 else None]
    torch.distributed.broadcast_object_list(uid, src=0)
    try:
        with tla_dist.distributed.ShmemRuntime(
            uid[0],
            rank,
            world,
            32 << 20,
            device_id=device,
            transport='mte' if args.transport == 'auto' else args.transport,
        ) as runtime:
            print(f"rank={rank} SHMEM initialized", flush=True)
            flag, counter = (runtime.symmetric_tensor((1, 16), torch.int32) for _ in range(2))
            flag.zero_()
            counter.fill_(7)
            views = tuple(tla_dist.from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (flag, counter))
            user = (*views, tla.Int32(7), tla.Int32((rank + 1) % world))
            kernel = tla_dist.compile(synchronize, *user, SyncTransport(args.transport), False)
            print(f"rank={rank} compiled", flush=True)
            torch.npu.synchronize()
            runtime.barrier_all()
            print(f"rank={rank} launching", flush=True)
            kernel(*user, block_num=1)
            torch.npu.synchronize()
            if flag.cpu()[0, 0].item() != 1:
                raise RuntimeError('signal result differs from expected value 1')
            print(f"rank={rank} passed", flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
