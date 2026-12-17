# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""外部内存。用 pyACL 映射 HBM，验证 SHMEM 注册、地址转换、跨卡写入和注销。

torchrun --standalone --nproc-per-node=4 test_external_buffer.py [--fabric]
"""

import argparse
import ctypes as ct
import os
from contextlib import ExitStack


def checked(func, *args):
    """pyACL 查询和分配接口返回 (结果, 状态码)，其他接口直接返回状态码。"""
    result = func(*args)
    value, status = result if isinstance(result, tuple) else (None, result)
    if status:
        raise RuntimeError(f"{func.__name__} failed: {status}")
    return value


def export_fabric(handle):
    # CANN 9.2.1 的 pyACL 只封装了 V1。V2 按 aclrtMemFabricHandle 的定义写入 128 字节。
    export = ct.CDLL("libascendcl.so").aclrtMemExportToShareableHandleV2
    export.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int, ct.c_void_p]
    fabric = (ct.c_uint8 * 128)()
    disable_pid_validation, fabric_type = 1, 2
    checked(export, handle, disable_pid_validation, fabric_type, fabric)
    return fabric


def test_external_buffer(fabric=False):
    if "LOCAL_RANK" not in os.environ:
        import pytest

        pytest.skip("launch with torchrun on one Ascend 950 node")

    from acl import rt
    import shmem
    import torch
    import torch.distributed as dist
    from shmem.construct_tensor import construct_tensor_from_ptr

    rank, size = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if size != int(os.environ["LOCAL_WORLD_SIZE"]) or size < 2:
        raise ValueError("launch at least two ranks on one node")
    torch.npu.set_device(rank)
    with ExitStack() as stack:
        dist.init_process_group("gloo")
        stack.callback(dist.destroy_process_group)
        checked(shmem.set_conf_store_tls, False, "")
        uid = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        attr = shmem.InitAttr()
        native_uid = shmem.UniqueId.from_bytes(uid[0])
        checked(shmem.aclshmemx_set_attr_uniqueid_args, rank, size, 64 << 20, native_uid, attr)
        attr.option_attr.data_op_engine_type = shmem.OpEngineType.MTE

        # 按本卡 HBM 的最小分配粒度申请一块物理内存，映射到调用方的虚拟地址。
        prop = {
            "handleType": 0,
            "allocationType": 0,
            "memAttr": 4,
            "location": {"id": rank, "type": 1},
            "reserve": 0,
        }
        length = checked(rt.mem_get_allocation_granularity, prop, 0)
        owner = stack.enter_context(ExitStack())
        handle = checked(rt.malloc_physical, length, prop, 0)
        owner.callback(checked, rt.free_physical, handle)
        addr = checked(rt.reserve_mem_address, length, 0, 0, 0)
        owner.callback(checked, rt.release_mem_address, addr)
        checked(rt.map_mem, addr, length, 0, handle, 0)
        owner.callback(checked, rt.unmap_mem, addr)

        # 同一块映射内依次放发送行、保护行和接收行。
        width = 256
        checked(rt.memset, addr, length, 0, 3 * width)
        checked(rt.memset, addr, length, rank + 1, width)

        # 默认由 SHMEM 导出共享句柄。显式提供 Fabric 时，句柄存储须保留到初始化完成。
        optional = shmem.BufferOptionalAttr()
        optional.mem_handle = handle
        if fabric:
            shared = export_fabric(handle)
            optional.fabric_handle = ct.addressof(shared)
        desc = shmem.BufferDesc()
        desc.addr, desc.size, desc.optional_attr = addr, length, optional
        checked(shmem.aclshmemx_init_attr_with_buffers, shmem.InitMode.UNIQUEID, attr, [desc])
        try:
            src = shmem.aclshmemx_get_buffer_ptr(addr)
            dst = shmem.aclshmemx_get_buffer_ptr(addr + 2 * width)
            if not src or src != shmem.aclshmemx_get_heap_base() or dst != src + 2 * width:
                raise RuntimeError("incorrect symmetric address")
            shmem.aclshmem_putmem(dst, src, width, (rank + 1) % size)
            shmem.aclshmem_barrier_all()
            # 通过原始地址读取，验证对称地址和原始地址确实映射到同一块 HBM。
            received = construct_tensor_from_ptr(addr, (3, width), torch.uint8, torch.device(f"npu:{rank}")).cpu()
        finally:
            status = shmem.aclshmem_finalize()
            if status:
                owner.pop_all()  # 注销失败时，SHMEM 仍可能持有映射。
                raise RuntimeError(f"aclshmem_finalize failed: {status}")
        if shmem.aclshmemx_get_buffer_ptr(addr):
            raise RuntimeError("buffer still registered after finalize")
        owner.close()
        expected = torch.zeros_like(received)
        expected[0].fill_(rank + 1)
        expected[2].fill_((rank - 1) % size + 1)
        torch.testing.assert_close(received, expected, rtol=0, atol=0)
        dist.barrier()
    if rank == 0:
        print(f"PASS external_buffer fabric={fabric}, ranks={size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fabric", action="store_true")
    test_external_buffer(parser.parse_args().fabric)
