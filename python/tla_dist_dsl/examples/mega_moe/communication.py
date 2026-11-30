# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""AIV1 的非阻塞优先级循环：SwiGLU/MX quant > Dispatch > Combine。"""

from catlass import tla

from examples.mega_moe import combine, dispatch, protocol, schedule
from examples.mega_moe.activation import activate_tile
from examples.mega_moe.layouts import FusedLayout


@tla.jit
def dispatch_slice(
    packed,
    routes,
    prefix,
    data,
    scales,
    metadata,
    ready,
    ub,
    rank,
    worker,
    workers,
    wave,
    expert,
    begin,
    base,
    rows,
    cached_expert,
    cached_minimum,
    cached_maximum,
    cached_total,
    _layout: FusedLayout,
):
    owned = tla.Int32(1)
    # Only slices with fewer rows than workers can leave a worker empty.
    if rows < workers:
        _offset, owned = schedule.owned_rows(worker, workers, wave, base + begin, rows)
    minimum, maximum, total = cached_minimum, cached_maximum, cached_total
    if owned > 0:
        # 其他阶段复用 UB；每次都从本 worker 的 GM 备份恢复 prefix。
        dispatch.reload_dispatch_prefix(prefix, ub, worker, expert, _layout.dispatch)
        prefix_ub = tla.make_tensor(
            tla.recast_ptr(ub, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(_layout.dispatch.prefix_bytes // 4), tla.make_stride(1)),
        )
        # prefix 的 UB 副本会被其他阶段覆盖，但同一 expert 的统计量在本轮内不变。
        # 缓存由调用方以标量状态保存；world 为编译期配置，不在本轮内变化。
        if tla.const_expr(not _layout.decode):
            if cached_expert != expert:
                minimum, maximum, total = (
                    tla.Int32(0x7FFFFFFF),
                    tla.Int32(0),
                    tla.Int32(0),
                )
                for peer in tla.range(0, _layout.dispatch.world, 1):
                    count = dispatch.peer_count(prefix_ub, expert, peer, _layout.dispatch)
                    minimum, maximum, total = (
                        min(minimum, count),
                        max(maximum, count),
                        total + count,
                    )
                cached_expert = expert
        dispatch.dispatch_expert_slice_scratch(
            packed,
            routes,
            prefix_ub,
            data,
            scales,
            metadata,
            ready,
            rank,
            worker,
            workers,
            wave,
            expert,
            base,
            begin,
            begin + rows,
            total,
            minimum,
            maximum,
            tla.recast_ptr(ub + _layout.dispatch.prefix_bytes, dtype=tla.UInt8),
            _layout.dispatch,
        )
    return cached_expert, minimum, maximum, total


@tla.jit
def try_combine_slice(
    gmm2_output,
    metadata,
    expanded,
    gmm2_ready,
    ub,
    worker,
    workers,
    wave,
    expert,
    begin,
    base,
    rows,
    _layout: FusedLayout,
):
    """无本地任务或发送完成返回 1；尚未就绪返回 0，不阻塞优先级循环。"""
    owned_begin, owned_count = schedule.owned_rows(worker, workers, wave, base + begin, rows)
    completed = tla.Int32(0)
    if owned_count == 0:
        completed = tla.Int32(1)
    else:
        index = expert * _layout.dispatch.ready_stride + begin // 256 * _layout.dispatch.ready_words
        producers = min(
            workers,
            (rows + 255) // 256 * ((_layout.dispatch.hidden + 255) // 256),
        )
        ready = tla.arch.load_bypass_dcache(gmm2_ready.ptr_with_coord + index)
        if ready >= producers:
            combine.send_rows(
                gmm2_output,
                metadata,
                expanded,
                ub,
                base + begin + owned_begin,
                owned_count,
                _layout.combine,
            )
            completed = tla.Int32(1)
    return completed


@tla.jit
def run_priority(
    packed,
    routes,
    prefix,
    data,
    scales,
    metadata,
    dispatch_ready,
    gate_up,
    gmm1_ready,
    activation,
    activation_ready,
    quant_data,
    quant_scales,
    quant_ready,
    gmm2_output,
    gmm2_ready,
    expanded,
    ub,
    rank,
    worker,
    workers,
    _layout: FusedLayout,
):
    # 每条任务流只保留当前 slice。AIC/AIV0 的计算进度不影响通信 wave 身份。
    de, dt, dr, dn = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(-1)
    du, dw = tla.Int32(0), tla.Int32(0)
    ae, at, ar, an = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(-1)
    au, aw, start, sequence = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    ce, ct, cr, cn = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(-1)
    cu, cw = tla.Int32(0), tla.Int32(0)
    dse, db, dbase, dm = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    ase, ab, abase, am = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    cse, cb, cbase, cm = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
    mt, tiles, tile = tla.Int32(0), tla.Int32(0), tla.Int32(0)
    has_d, has_a, has_c = tla.Int32(1), tla.Int32(1), tla.Int32(1)
    next_d, next_a, next_c = tla.Int32(1), tla.Int32(1), tla.Int32(1)
    # 每次 kernel 调用重新初始化，各 AIV1 独立缓存，不占用显式 UB 区域。
    cached_expert = tla.Int32(-1)
    cached_minimum, cached_maximum, cached_total = (
        tla.Int32(0),
        tla.Int32(0),
        tla.Int32(0),
    )
    while has_d == 1 or has_a == 1 or has_c == 1:
        if next_a == 1:
            (
                ae,
                at,
                ar,
                an,
                au,
                aw,
                start,
                ase,
                ab,
                abase,
                am,
                mt,
                tiles,
                tile,
                has_a,
            ) = schedule.next_owned_slice(
                prefix,
                worker,
                workers,
                ae,
                at,
                ar,
                an,
                au,
                aw,
                start,
                _layout,
            )
            next_a = tla.Int32(0)
        if next_d == 1:
            de, dt, dr, dn, du, dw, dse, db, dbase, dm, has_d = schedule.plan_next_expert_slice(
                prefix,
                worker,
                de,
                dt,
                dr,
                dn,
                du,
                dw,
                _layout,
            )
            next_d = tla.Int32(0)
        if next_c == 1:
            ce, ct, cr, cn, cu, cw, cse, cb, cbase, cm, has_c = schedule.plan_next_expert_slice(
                prefix,
                worker,
                ce,
                ct,
                cr,
                cn,
                cu,
                cw,
                _layout,
            )
            next_c = tla.Int32(0)
        can_activate = tla.Int32(0)
        if has_a == 1:
            produced = tla.arch.load_bypass_dcache(gmm1_ready.ptr_with_coord + worker * _layout.dispatch.ready_words)
            if produced >= sequence + 1:
                can_activate = tla.Int32(1)
        if can_activate == 1:
            m, n, rows, columns = schedule.block_coord(tile, mt, am, _layout.intermediate, _layout.gmm1_tile_n)
            activate_tile(
                gate_up,
                activation,
                activation_ready,
                quant_data,
                quant_scales,
                quant_ready,
                ub,
                ase,
                abase + ab + m,
                ab + m,
                n,
                rows,
                columns,
                _layout,
            )
            sequence += 1
            tile += workers
            if tile >= tiles:
                next_a = tla.Int32(1)
        elif has_d == 1:
            cached_expert, cached_minimum, cached_maximum, cached_total = dispatch_slice(
                packed,
                routes,
                prefix,
                data,
                scales,
                metadata,
                dispatch_ready,
                ub,
                rank,
                worker,
                workers,
                dw,
                dse,
                db,
                dbase,
                dm,
                cached_expert,
                cached_minimum,
                cached_maximum,
                cached_total,
                _layout,
            )
            next_d = tla.Int32(1)
        elif has_c == 1:
            completed = try_combine_slice(
                gmm2_output,
                metadata,
                expanded,
                gmm2_ready,
                ub,
                worker,
                workers,
                cw,
                cse,
                cb,
                cbase,
                cm,
                _layout,
            )
            if completed == 1:
                next_c = tla.Int32(1)
            else:
                # 保留当前 slice；GMM2 可能还在等待本 AIV1 的激活。
                protocol.poll_backoff()
        elif has_a == 1:
            protocol.poll_backoff()
