# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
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
    OUTPUT_SENTINEL,
    SENTINEL,
    TASK_SENTINEL,
)
from examples.mega_moe.layouts import (
    DispatchLayout,
    FusedLayout,
    GmmLayout,
    PackLayout,
)


def _validate_sizes(tokens: int, capacity: int) -> None:
    """检查实际 token 数与输入容量。"""
    if tokens <= 0 or capacity < tokens:
        raise ValueError("tokens must be positive and capacity must be at least tokens")


def reference_pack(x: Any, scales: Any, layout: PackLayout, capacity: int) -> Any:
    """构造有效记录和零填充，额外容量保留 0xA5 哨兵。"""
    import torch

    tokens = x.shape[0]
    _validate_sizes(tokens, capacity)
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


def _validate_tokens(tokens: int, layout: DispatchLayout) -> None:
    if tokens <= 0 or tokens > layout.capacity:
        raise ValueError("tokens must be positive and no larger than capacity")


def reference_route(inputs: list[Any], rank: int, layout: DispatchLayout, epoch: int) -> tuple[Any, Any]:
    """生成路由与 epoch 计数，保留未写区域的哨兵。"""
    import torch

    if len(inputs) != layout.world or not 0 <= rank < layout.world or not 0x80 <= epoch <= 0xFF:
        raise ValueError("invalid inputs, rank or epoch")
    routes = torch.full(
        (layout.route_rows, layout.slot_elements),
        SENTINEL,
        dtype=torch.int32,
    )
    counts = torch.full(layout.count_shape, SENTINEL, dtype=torch.int32)
    for source, ids in enumerate(inputs):
        if ids.ndim != 2 or ids.shape[1] != layout.topk or ids.dtype != torch.int32:
            raise ValueError("topk inputs must be Int32 [B,K]")
        _validate_tokens(ids.shape[0], layout)
        if ((ids < 0) | (ids >= layout.total_experts)).any():
            raise ValueError("expert id is out of range")
        ordered = ids.sort(dim=1).values
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("expert ids must be distinct within each token")
        for expert in range(layout.experts_per_rank):
            indices = (ids.flatten() == rank * layout.experts_per_rank + expert).nonzero().flatten().to(torch.int32)
            routes[expert * layout.world + source, : indices.numel()] = indices
            word = (epoch << 24) | indices.numel()
            if layout.decode:
                counts[source, expert] = word - (1 << 32)
            else:
                counts[expert, source] = word - (1 << 32)
    return routes, counts


def reference_counts(raw: Any, layout: DispatchLayout) -> tuple[Any, Any]:
    """按 [expert,source_rank] 扫描，裁剪专家行数并保留完整 prefix。"""
    import torch

    if tuple(raw.shape) != (layout.experts_per_rank, layout.world):
        raise ValueError("raw counts must have shape [experts_per_rank, world]")
    values = raw.cpu().to(torch.int64)
    if (values < 0).any() or (values >= 1 << 24).any() or values.sum().item() >= 1 << 31:
        raise ValueError("counts must fit 24 bits and the prefix must fit int32")
    prefix = values.flatten().cumsum(0)
    ends = prefix.reshape(layout.experts_per_rank, layout.world)[:, -1].clamp(max=layout.max_output)
    totals = ends - torch.cat((torch.zeros(1, dtype=torch.int64), ends[:-1]))
    return prefix.to(torch.int32), totals.to(torch.int32)


def _peer_order(rank: int, layout: DispatchLayout) -> list[int]:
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


def reference_dispatch(records: list[Any], ids: list[Any], rank: int, layout: DispatchLayout) -> dict[str, Any]:
    """逐轮轮询 peer 队列，在 slice 内按 peer 合并输出。"""
    import torch

    if len(records) != layout.world or len(ids) != layout.world or not 0 <= rank < layout.world:
        raise ValueError("records/ids must cover every rank")
    for record, topk in zip(records, ids):
        if record.dtype != torch.uint8 or tuple(record.shape) != (
            layout.capacity,
            layout.record_bytes,
        ):
            raise ValueError("packed records must be UInt8 [capacity,record_bytes]")
        if topk.dtype != torch.int32 or topk.ndim != 2 or topk.shape[1] != layout.topk:
            raise ValueError("top-k must be Int32 [B,K]")
        if not 0 < topk.shape[0] <= layout.capacity:
            raise ValueError("token count exceeds capacity")
        if ((topk < 0) | (topk >= layout.world * layout.experts_per_rank)).any():
            raise ValueError("expert id is out of range")
        ordered = topk.sort(dim=1).values
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("expert ids must be distinct within each token")
    routes = torch.full(
        (layout.route_rows, layout.slot_elements),
        SENTINEL,
        dtype=torch.int32,
    )
    prefix = torch.full((1, layout.prefix_stride), SENTINEL, dtype=torch.int32)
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
    base, groups_left, cumulative = 0, layout.m_groups_per_wave, 0
    peers = _peer_order(rank, layout)
    for expert in range(layout.experts_per_rank):
        queues = []
        for source in range(layout.world):
            queue = (ids[source].flatten() == rank * layout.experts_per_rank + expert).nonzero().flatten().tolist()
            queues.append(queue)
            routes[expert * layout.world + source, : len(queue)] = torch.tensor(queue, dtype=torch.int32)
            cumulative += len(queue)
            prefix[0, expert * layout.world + source] = cumulative
        if layout.decode:
            stream = []
            for peer, queue in enumerate(queues):
                stream.extend((peer, q) for q in queue)
        else:
            # slice 内按 peer 合并，保持轮询配额。
            stream = [
                (peer, queues[peer][ordinal])
                for ordinal in range(max(map(len, queues), default=0))
                for peer in peers
                if ordinal < len(queues[peer])
            ]
        rows = max(0, min(len(stream), layout.max_output - base))
        begin = 0
        while begin < rows:
            if groups_left == 0:
                groups_left = layout.m_groups_per_wave
            end = min(rows, begin + groups_left * 256)
            selected = stream[begin:end]
            grouped = selected
            if not layout.decode:
                grouped = []
                for peer in peers:
                    grouped.extend(item for item in selected if item[0] == peer)
            for local, (peer, q) in enumerate(grouped, begin):
                token, slot = divmod(q, layout.topk)
                row = base + local
                data[row] = records[peer][token, : layout.hidden]
                scales[row] = records[peer][
                    token,
                    layout.data_bytes : layout.data_bytes + layout.output_scale_bytes,
                ]
                meta[row].zero_()
                meta[row, :3] = torch.tensor([peer, token, slot], dtype=torch.int32)
            groups_left -= (end - begin + 255) // 256
            begin = end
        for tile in range((rows + 255) // 256):
            ready[expert, tile * layout.ready_words] = min(256, rows - tile * 256)
        base += len(stream)
    return {
        "routes": routes,
        "prefix": prefix,
        "data": data,
        "scales": scales,
        "metadata": meta,
        "ready": ready,
    }


def reference_tasks(expert_rows: list[int], layout: FusedLayout) -> list[list[int]]:
    """按 wave 和 swizzle=3 生成专家 tile 参考任务。"""
    if len(expert_rows) != layout.dispatch.experts_per_rank or any(
        isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in expert_rows
    ):
        raise ValueError("expert_rows must contain one nonnegative integer per expert")
    if sum(expert_rows) >= 1 << 31:
        raise ValueError("expert row total must fit int32")
    tasks = []
    groups_left, wave, base = layout.dispatch.m_groups_per_wave, 0, 0
    n_tiles = layout.gmm1_tiles_per_m
    tile_n = layout.gmm1_tile_n

    # 任务字段：expert, m, n, actual_m, actual_n, count, wave, begin, base。

    for expert, rows in enumerate(expert_rows):
        begin = 0
        while begin < rows:
            if groups_left == 0:
                groups_left, wave = layout.dispatch.m_groups_per_wave, wave + 1
            count = min(rows - begin, groups_left * 256)
            m_tiles = (count + 255) // 256
            for index in range(m_tiles * n_tiles):
                group = index // (3 * n_tiles)
                group_rows = min(3, m_tiles - group * 3)
                inner = index % (3 * n_tiles)
                m_tile = group * 3 + inner % group_rows
                n_tile = inner // group_rows
                if group % 2:
                    n_tile = n_tiles - n_tile - 1
                tasks.append(
                    [
                        expert,
                        m_tile * 256,
                        n_tile * tile_n,
                        min(256, count - m_tile * 256),
                        min(tile_n, layout.intermediate - n_tile * tile_n),
                        count,
                        wave,
                        begin,
                        base,
                    ]
                    + [TASK_SENTINEL] * 7
                )
            groups_left -= m_tiles
            begin += count
        base += rows
    return tasks


def reference_gmm1(
    data: Any,
    scales: Any,
    weights: Any,
    weight_scales: Any,
    expert_rows: list[int],
    layout: GmmLayout,
) -> Any:
    """独立解码 FP4 和 MX scale，计算 GMM1。"""
    import torch

    total = sum(expert_rows)
    output = torch.full((total + 3, layout.n), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    a = data.cpu().contiguous().view(torch.float8_e4m3fn).float()
    sa = torch.exp2(scales.cpu().float() - 127).repeat_interleave(32, dim=1)
    raw = weights.cpu().view(torch.uint8)[: layout.experts, : layout.weight_bytes]
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(layout.experts, layout.k // 32, layout.n // 16, 16, 32)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    decoded = lut[codes.long()].permute(0, 1, 4, 2, 3).reshape(layout.experts, layout.k, layout.n)
    sb = weight_scales.cpu()[: layout.experts, : layout.n * layout.scale_groups]
    sb = torch.exp2(sb.reshape(layout.experts, layout.n, layout.scale_groups).float() - 127)
    decoded *= sb.repeat_interleave(32, dim=2).transpose(1, 2)
    begin = 0
    for e, rows in enumerate(expert_rows):
        output[begin : begin + rows] = ((a[begin : begin + rows] * sa[begin : begin + rows]) @ decoded[e]).bfloat16()
        begin += rows
    return output


def reference_swiglu(gate_up: Any, clamp_limit=FLOAT32_MAX):
    import torch

    gate, up = gate_up.cpu().float().chunk(2, dim=1)
    gate = gate.clamp_max(clamp_limit)
    up = up.clamp(-clamp_limit, clamp_limit)
    return (gate / (1.0 + torch.exp(-gate)) * up).bfloat16()


def expert_rows_from_prefix(prefix: Any, layout: FusedLayout):
    raw = prefix[0, : layout.dispatch.prefix_elements].tolist()
    previous, rows = 0, []
    for e in range(layout.dispatch.experts_per_rank):
        end = raw[(e + 1) * layout.dispatch.world - 1]
        rows.append(min(end, layout.dispatch.max_output) - min(previous, layout.dispatch.max_output))
        previous = end
    return rows


def reference_dispatch_gmm1_swiglu(x, scales, ids, weights, weight_scales, layout: FusedLayout, workers=3, epoch=0x80):
    """一次打包所有 rank 的输入，按 rank 顺序返回 Dispatch/GMM1/SwiGLU 参考结果。"""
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
    records = [reference_pack(a, s, d.pack, d.capacity) for a, s in zip(x, scales)]
    return [
        _reference_dispatch_rank(records, ids, weights[rank], weight_scales[rank], rank, layout, workers, epoch)
        for rank in range(d.world)
    ]


def _reference_dispatch_rank(records, ids, weights, weight_scales, rank, layout: FusedLayout, workers, epoch):
    """使用共用的 packed 输入，构造单 rank 的前半段数值和就绪计数。"""
    import torch

    d = layout.dispatch
    result = reference_dispatch(records, ids, rank, d)
    rows = expert_rows_from_prefix(result["prefix"], layout)
    total = sum(rows)
    gate_up = torch.full((d.output_rows, 2 * layout.intermediate), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    gate_up[:total] = reference_gmm1(result["data"], result["scales"], weights, weight_scales, rows, layout.gmm1)[
        :total
    ]
    activation = torch.full((d.output_rows, layout.intermediate), OUTPUT_SENTINEL, dtype=torch.bfloat16)
    activation[:total] = reference_swiglu(gate_up[:total], layout.clamp_limit)
    if layout.decode:
        gate_up = gate_up.reshape(d.output_rows, 2, layout.intermediate // 128, 128)
        gate_up = gate_up.transpose(1, 2).reshape(d.output_rows, 2 * layout.intermediate)
    sequence = torch.full((workers + 1, d.ready_words), SENTINEL, dtype=torch.int32)
    sequence[:workers, :] = 0
    tasks = reference_tasks(rows, layout)  # 仅供 CPU 校验，不传入 kernel。
    for task in range(len(tasks)):
        sequence[task % workers, 0] += 1
    activation_ready = result["ready"].clone()
    activation_ready[activation_ready != SENTINEL] = 0
    for e, count in enumerate(rows):
        activation_ready[e, : ((count + 255) // 256) * d.ready_words : d.ready_words] = layout.gmm1_tiles_per_m
    result.update(
        gate_up=gate_up,
        activation=activation,
        gmm1_ready=sequence,
        activation_ready=activation_ready,
        expert_rows=rows,
    )
    routes, counts = reference_route(ids, rank, d, epoch)
    raw = counts[: d.experts_per_rank]
    if d.decode:
        raw = counts[: d.world, : d.experts_per_rank].transpose(0, 1)
    raw = raw.to(torch.int64).bitwise_and(0xFFFFFF)
    prefix_values, totals = reference_counts(raw, d)
    if not torch.equal(routes, result["routes"]):
        raise AssertionError("reference routes mismatch")
    if not torch.equal(prefix_values, result["prefix"][0, : d.prefix_elements]):
        raise AssertionError("reference prefix mismatch")
    result["prefix"] = result["prefix"].expand(workers, -1).contiguous()
    experts = torch.full((workers, d.expert_stride), SENTINEL, dtype=torch.int32)
    experts[:, : d.experts_per_rank] = totals
    count_ready = torch.zeros((workers, d.ready_words), dtype=torch.int32)
    count_ready[:, 0] = 1
    result.update(
        packed=records[rank],
        counts=counts,
        expert_counts=experts,
        count_ready=count_ready,
    )
    return result
