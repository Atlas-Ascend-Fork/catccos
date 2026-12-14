# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host setup for SHMEM examples using MTE or node-major UDMA/RDMA groups."""

import os


def resolve_group_size(group_size, rank_size, ranks_per_node=None):
    if group_size is None:
        group_size = ranks_per_node if ranks_per_node is not None and ranks_per_node < rank_size else 0
    if group_size < 0 or (group_size and rank_size % group_size):
        raise ValueError("group size must be zero or a positive divisor of rank size")
    if ranks_per_node is not None and (group_size or rank_size) != ranks_per_node:
        raise ValueError("group size must match LOCAL_WORLD_SIZE; MTE requires a single node")
    return group_size


def shmem_ip_port(inter_node, port):
    if not inter_node and port is None:
        return None
    port = 8788 if port is None else port
    if not 1 <= port <= 65535 or port == int(os.environ["MASTER_PORT"]):
        raise ValueError("--shmem-port must be in [1, 65535] and differ from MASTER_PORT")
    host = os.environ["MASTER_ADDR"]
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"tcp://{host}:{port}"


def check_shmem(status, operation):
    if status not in (None, 0):
        raise RuntimeError(f"{operation} failed with status {status}")


def init_shmem(shmem, dist, rank, rank_size, heap_bytes, group_size, ip_port):
    check_shmem(shmem.set_conf_store_tls(False, ""), "set_conf_store_tls")
    attr = shmem.InitAttr()
    if ip_port is None:
        ids = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(ids, src=0)
        if not group_size:
            check_shmem(shmem.aclshmem_init_using_unique_id(rank, rank_size, heap_bytes, ids[0]), "SHMEM UID init")
            return
        uid = shmem.UniqueId.from_bytes(bytes(ids[0]))
        check_shmem(shmem.aclshmemx_set_attr_uniqueid_args(rank, rank_size, heap_bytes, uid, attr), "set UID")
        mode = shmem.InitMode.UNIQUEID
    else:
        mode = shmem.InitMode.DEFAULT
        attr.my_rank, attr.n_ranks = rank, rank_size
        attr.local_mem_size, attr.ip_port = heap_bytes, ip_port
        if attr.ip_port != ip_port:
            raise ValueError("ip_port exceeds the SHMEM address capacity")
        attr.option_attr.sockFd = -1

    engine = shmem.OpEngineType
    mask = 0
    if group_size > 1:
        check_shmem(shmem.aclshmemx_set_qp_num(engine.UDMA, 1), "set UDMA QP count")
        attr.runtime_config.udma_shared_jetty = shmem.ConfigState.DISABLED
        mask |= int(engine.UDMA)
    if 0 < group_size < rank_size:
        check_shmem(shmem.aclshmemx_set_qp_num(engine.ROCE, 1), "set RoCE QP count")
        mask |= int(engine.ROCE)
    attr.option_attr.data_op_engine_type = engine(mask) if mask else engine.MTE
    check_shmem(shmem.aclshmemx_init_attr(mode, attr), f"SHMEM init ({ip_port or 'UID'})")


def validate_udma_routes(shmem, dist, rank, rank_size, group_size):
    if group_size <= 1:
        return
    first_peer = rank // group_size * group_size
    error = None
    try:
        query = getattr(shmem, "aclshmemx_get_qp_net_layer", None)
        if query is None:
            from shmem._pyshmem import aclshmemx_get_qp_net_layer as query
        for peer in range(first_peer, first_peer + group_size):
            if peer != rank:
                status, _ = query(shmem.OpEngineType.UDMA, peer, 0)
                check_shmem(status, f"rank {rank} to UDMA peer {peer}, QP 0")
    except (ImportError, RuntimeError) as exc:
        error = str(exc)
    errors = [None] * rank_size
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"SHMEM route validation failed: {errors}")
