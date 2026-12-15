# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""各阶段的 CPU 输入构造与独立参考实现。"""

from __future__ import annotations

from typing import Any

from examples.mega_moe.constants import (
    BYTE_SENTINEL,
    FLOAT32_MAX,
    GMM_TILE_M,
    GMM2_ISSUED_WORD,
    OUTPUT_SENTINEL,
    ROUTE_COUNT_BITS,
    ROUTE_COUNT_MASK,
    SENTINEL,
)
from examples.mega_moe.layouts import (
    DispatchLayout,
    FusedLayout,
    GmmLayout,
    PackLayout,
    ceil_div,
)


def reference_pack(x: Any, scales: Any, layout: PackLayout, capacity: int) -> Any:
    """构造有效记录和零填充，额外容量保留 0xA5 哨兵。"""
    import torch

    tokens = x.shape[0]
    if tokens <= 0 or capacity < tokens:
        raise ValueError("tokens must be positive and capacity must be at least tokens")
    if x.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("reference inputs must use UInt8 storage")
    if tuple(x.shape) != (tokens, layout.hidden) or tuple(scales.shape) != (
        tokens,
        layout.scale_bytes,
    ):
        raise ValueError("input shapes do not match the packing layout")
    # 仅清零有效 B 行，额外容量保留越界写哨兵。
    result = torch.full((capacity, layout.record_bytes), 0xA5, dtype=torch.uint8)
    result[:tokens].zero_()
    result[:tokens, : layout.hidden] = x.cpu()
    result[:tokens, layout.data_bytes : layout.data_bytes + layout.scale_bytes] = scales.cpu()
    return result


def reference_routes(inputs: list[Any], rank: int, layout: DispatchLayout, epoch: int) -> tuple[Any, Any]:
    """生成路由与 epoch 计数，保留未写区域的哨兵。"""
    import torch

    if len(inputs) != layout.world or not 0 <= rank < layout.world or not 0x80 <= epoch <= 0xFF:
        raise ValueError("invalid inputs, rank or epoch")
    routes = torch.full(
        (layout.route_rows, layout.slot_elements),
        SENTINEL,
        dtype=torch.int32,
    )
    route_counts = torch.full(layout.count_shape, SENTINEL, dtype=torch.int32)
    for source, ids in enumerate(inputs):
        if ids.ndim != 2 or ids.shape[1] != layout.topk or ids.dtype != torch.int32:
            raise ValueError("topk inputs must be Int32 [B,K]")
        if not 0 < ids.shape[0] <= layout.capacity:
            raise ValueError("tokens must be positive and no larger than capacity")
        if ((ids < 0) | (ids >= layout.total_experts)).any():
            raise ValueError("expert id is out of range")
        ordered = ids.sort(dim=1).values
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("expert ids must be distinct within each token")
        for expert in range(layout.experts_per_rank):
            indices = (ids.flatten() == rank * layout.experts_per_rank + expert).nonzero().flatten().to(torch.int32)
            routes[expert * layout.world + source, : indices.numel()] = indices
            word = (epoch << ROUTE_COUNT_BITS) | indices.numel()
            if layout.decode:
                route_counts[source, expert] = word - (1 << 32)
            else:
                route_counts[expert, source] = word - (1 << 32)
    return routes, route_counts


def reference_count_prefix(raw: Any, layout: DispatchLayout) -> tuple[Any, Any]:
    """按 [expert,source_rank] 扫描，裁剪专家行数并保留完整 prefix。"""
    import torch

    if tuple(raw.shape) != (layout.experts_per_rank, layout.world):
        raise ValueError("raw counts must have shape [experts_per_rank, world]")
    values = raw.cpu().to(torch.int64)
    if (values < 0).any() or (values > ROUTE_COUNT_MASK).any() or values.sum().item() >= 1 << 31:
        raise ValueError("counts must fit 24 bits and the prefix must fit int32")
    prefix = values.flatten().cumsum(0)
    ends = prefix.reshape(layout.experts_per_rank, layout.world)[:, -1].clamp(max=layout.max_output)
    totals = ends - torch.cat((torch.zeros(1, dtype=torch.int64), ends[:-1]))
    return prefix.to(torch.int32), totals.to(torch.int32)


def _pe_order(rank: int, layout: DispatchLayout) -> list[int]:
    if not 0 < layout.ranks_per_node < layout.world:
        return [(rank + ordinal) % layout.world for ordinal in range(layout.world)]
    nodes = layout.world // layout.ranks_per_node
    result = []
    for ordinal in range(layout.world):
        offset = ordinal % nodes
        if offset < 2:
            offset = 1 - offset
        node = (rank // layout.ranks_per_node + offset) % nodes
        local = (rank % layout.ranks_per_node + ordinal // nodes) % layout.ranks_per_node
        result.append(node * layout.ranks_per_node + local)
    return result


def reference_dispatch(
    records: list[Any],
    routes: Any,
    pe_counts: Any,
    expert_rows: list[int],
    rank: int,
    layout: DispatchLayout,
) -> dict[str, Any]:
    """用打包记录、路由索引和计数构造本卡的 Dispatch 输出。"""
    import torch

    data = torch.full((layout.output_rows, layout.hidden), BYTE_SENTINEL, dtype=torch.uint8)
    scales = torch.full(
        (layout.output_rows, layout.output_scale_bytes),
        BYTE_SENTINEL,
        dtype=torch.uint8,
    )
    meta = torch.full((layout.output_rows, 8), SENTINEL, dtype=torch.int32)
    ready = torch.full((layout.experts_per_rank + 1, layout.ready_stride), SENTINEL, dtype=torch.int32)
    ready[
        : layout.experts_per_rank,
        : layout.ready_tiles * layout.ready_words,
    ] = 0
    base, groups_left = 0, layout.m_groups_per_wave
    pes = _pe_order(rank, layout)
    for expert, (counts, rows) in enumerate(zip(pe_counts.tolist(), expert_rows, strict=True)):
        queues = [routes[expert * layout.world + source, :count].tolist() for source, count in enumerate(counts)]
        if layout.decode:
            stream = [(pe, q) for pe, queue in enumerate(queues) for q in queue]
        else:
            # slice 内按 PE 合并，保持轮询配额。
            stream = [
                (pe, queues[pe][ordinal])
                for ordinal in range(max(map(len, queues), default=0))
                for pe in pes
                if ordinal < len(queues[pe])
            ]
        begin = 0
        while begin < rows:
            if groups_left == 0:
                groups_left = layout.m_groups_per_wave
            end = min(rows, begin + groups_left * GMM_TILE_M)
            selected = stream[begin:end]
            grouped = selected
            if not layout.decode:
                grouped = [item for pe in pes for item in selected if item[0] == pe]
            for local, (pe, q) in enumerate(grouped, begin):
                token, slot = divmod(q, layout.topk)
                row = base + local
                data[row] = records[pe][token, : layout.hidden]
                scales[row] = records[pe][
                    token,
                    layout.data_bytes : layout.data_bytes + layout.output_scale_bytes,
                ]
                meta[row].zero_()
                meta[row, :3] = torch.tensor([pe, token, slot], dtype=torch.int32)
            groups_left -= ceil_div(end - begin, GMM_TILE_M)
            begin = end
        for tile in range(ceil_div(rows, GMM_TILE_M)):
            ready[expert, tile * layout.ready_words] = min(GMM_TILE_M, rows - tile * GMM_TILE_M)
        base += rows
    return {
        "data": data,
        "scales": scales,
        "metadata": meta,
        "ready": ready,
    }


def wave_plan(expert_rows, budget):
    """可审阅的 host 调度参考：(wave, expert, begin, rows, global_base)。"""
    if budget <= 0 or any(rows < 0 for rows in expert_rows):
        raise ValueError("budget must be positive and row counts nonnegative")
    used = wave = base = 0
    result = []
    for expert, rows in enumerate(expert_rows):
        begin = 0
        while begin < rows:
            if used == budget:
                used, wave = 0, wave + 1
            count = min(rows - begin, (budget - used) * GMM_TILE_M)
            result.append((wave, expert, begin, count, base))
            used += ceil_div(count, GMM_TILE_M)
            begin += count
        base += rows
    return result


def _reference_issued_counts(expert_rows: list[int], layout: FusedLayout, workers: int):
    """按 wave slice 计算每个 AIC 的 GMM1 tile 和 GMM2 slice 提交次数。"""
    import torch

    d = layout.dispatch
    issued = torch.full((workers + 1, d.ready_words), SENTINEL, dtype=torch.int32)
    issued[:workers].zero_()

    total_m_tiles = 0
    gmm2_start = 0
    gmm2_tiles_per_m = layout.gmm2.tiles_per_m
    for _, _, _, count, _ in wave_plan(expert_rows, d.m_groups_per_wave):
        m_tiles = ceil_div(count, GMM_TILE_M)
        total_m_tiles += m_tiles
        gmm2_tiles = m_tiles * gmm2_tiles_per_m
        # 每个参与的 AIC 对当前 slice 计一次，下一 slice 的起点按完整 tile 数推进。
        for offset in range(min(workers, gmm2_tiles)):
            issued[(gmm2_start + offset) % workers, GMM2_ISSUED_WORD] += 1
        gmm2_start = (gmm2_start + gmm2_tiles) % workers

    # GMM1 从 AIC 0 开始，所有 tile 连续轮转。
    full_rounds, remainder = divmod(total_m_tiles * layout.gmm1.tiles_per_m, workers)
    issued[:workers, 0] = full_rounds
    issued[:remainder, 0] += 1
    return issued


def decode_e8m0(scales):
    """E8M0 的 0..254 对应 2^(code-127)，255 表示 NaN。"""
    import torch

    codes = scales.cpu().view(torch.uint8)
    return torch.exp2(codes.float() - 127).masked_fill_(codes == 255, float("nan"))


def reference_projection(data, scales, weights, weight_scales, expert_rows, layout: GmmLayout, output_rows):
    """逐专家解码 NZ 权重，避免为全部专家同时创建 FP32 矩阵和索引。"""
    import torch

    if len(expert_rows) != layout.experts or any(n < 0 for n in expert_rows):
        raise ValueError("expert_rows must contain one nonnegative count per expert")
    output = torch.full((output_rows, layout.n), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
    begin = 0
    for expert, rows in enumerate(expert_rows):
        if not rows:
            continue
        end = begin + rows
        raw = weights[expert, : layout.weight_bytes].cpu().view(torch.uint8)
        codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(layout.k // 32, layout.n // 16, 16, 32)
        decoded = lut[codes.long()].permute(0, 3, 1, 2).reshape(layout.k, layout.n)
        sb = decode_e8m0(weight_scales[expert, : layout.n * layout.scale_groups]).reshape(layout.n, layout.scale_groups)
        decoded *= sb.repeat_interleave(32, dim=1).T
        a = data[begin:end].cpu().view(torch.float8_e4m3fn).float()
        a *= decode_e8m0(scales[begin:end]).repeat_interleave(32, dim=1)
        output[begin:end] = (a @ decoded).bfloat16()
        begin = end
    return output


def reference_gmm1(
    data: Any,
    scales: Any,
    weights: Any,
    weight_scales: Any,
    expert_rows: list[int],
    layout: GmmLayout,
) -> Any:
    """独立解码 FP4 和 MX scale，计算 GMM1。"""
    return reference_projection(data, scales, weights, weight_scales, expert_rows, layout, sum(expert_rows) + 3)


def reference_swiglu(gate_up: Any, clamp_limit=FLOAT32_MAX):
    import torch

    gate, up = gate_up.cpu().float().chunk(2, dim=1)
    gate = gate.clamp_max(clamp_limit)
    up = up.clamp(-clamp_limit, clamp_limit)
    return (gate / (1.0 + torch.exp(-gate)) * up).bfloat16()


def reference_swiglu_from_interleaved(gate_up: Any, layout: FusedLayout):
    """将设备交错存储的 gate/up 恢复为平面布局并计算 CPU SwiGLU 参考。"""
    rows, columns = gate_up.shape
    tile_n = layout.gmm1_tile_n
    planar = gate_up.reshape(rows, layout.intermediate // tile_n, 2, tile_n).transpose(1, 2)
    return reference_swiglu(planar.reshape(rows, columns), layout.clamp_limit)


def reference_dispatch_gmm1_swiglu(x, scales, ids, weights, weight_scales, layout: FusedLayout, workers=3, epoch=0x80):
    """先为每个来源 rank 执行一次 Pack，再按 rank 计算 Route 到 SwiGLU 的参考结果。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or not 0x80 <= epoch <= 0xFF:
        raise ValueError("epoch must be an integer in 0x80..0xff")
    d = layout.dispatch
    if any(len(values) != d.world for values in (x, scales, ids, weights, weight_scales)):
        raise ValueError("inputs and expert weights must cover every rank")
    for tokens, sf in zip(x, scales):
        if tuple(tokens.shape) != (layout.tokens, d.hidden):
            raise ValueError("token shape must match [B,H]")
        if tuple(sf.shape) != (layout.tokens, d.scale_bytes):
            raise ValueError("scale shape must match [B,ceil(H/32)]")
    if any(tuple(topk.shape) != (layout.tokens, d.topk) for topk in ids):
        raise ValueError("top-k shape must match [B,K]")
    packed_records = [reference_pack(a, s, d.pack, d.capacity) for a, s in zip(x, scales)]
    return [
        _reference_dispatch_rank(packed_records, ids, weights[rank], weight_scales[rank], rank, layout, workers, epoch)
        for rank in range(d.world)
    ]


def _reference_dispatch_rank(packed_records, ids, weights, weight_scales, rank, layout: FusedLayout, workers, epoch):
    """使用共享的 Pack 结果，依次计算单 rank 的 Route、Count、Dispatch 和专家输出。"""
    import torch

    d = layout.dispatch
    routes, route_counts = reference_routes(ids, rank, d, epoch)
    if d.decode:
        pe_counts = route_counts[: d.world, : d.experts_per_rank].transpose(0, 1)
    else:
        pe_counts = route_counts[: d.experts_per_rank]
    pe_counts = pe_counts.to(torch.int64).bitwise_and(ROUTE_COUNT_MASK)
    prefix_values, totals = reference_count_prefix(pe_counts, d)
    rows = totals.tolist()
    result = reference_dispatch(packed_records, routes, pe_counts, rows, rank, d)
    total = sum(rows)
    gate_up = torch.full((d.output_rows, 2 * layout.intermediate), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    gate_up[:total] = reference_gmm1(result["data"], result["scales"], weights, weight_scales, rows, layout.gmm1)[
        :total
    ]
    activation = torch.full((d.output_rows, layout.intermediate), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    activation[:total] = reference_swiglu(gate_up[:total], layout.clamp_limit)
    gate_up = gate_up.reshape(d.output_rows, 2, layout.intermediate // 128, 128)
    gate_up = gate_up.transpose(1, 2).reshape(d.output_rows, 2 * layout.intermediate)
    sequence = _reference_issued_counts(rows, layout, workers)
    activation_ready = result["ready"].clone()
    activation_ready[activation_ready != SENTINEL] = 0
    for e, count in enumerate(rows):
        activation_ready[e, : ceil_div(count, GMM_TILE_M) * d.ready_words : d.ready_words] = layout.gmm1.tiles_per_m
    prefix = torch.full((workers, d.prefix_stride), SENTINEL, dtype=torch.int32)
    prefix[:, : d.prefix_elements] = prefix_values
    experts = torch.full((workers, d.expert_stride), SENTINEL, dtype=torch.int32)
    experts[:, : d.experts_per_rank] = totals
    count_ready = torch.zeros((workers, d.ready_words), dtype=torch.int32)
    count_ready[:, 0] = 1
    result.update(
        packed=packed_records[rank],
        routes=routes,
        route_counts=route_counts,
        prefix=prefix,
        expert_counts=experts,
        count_ready=count_ready,
        gate_up=gate_up,
        activation=activation,
        gmm1_ready=sequence,
        activation_ready=activation_ready,
        expert_rows=rows,
    )
    return result
