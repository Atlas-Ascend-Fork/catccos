# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Launch 前的权重准备：路由专家的 NZ 存储到 Parity GMM 布局，以及共享专家的 FP8 权重。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch

from examples.mega_moe.constants import BYTE_SENTINEL, WEIGHT_SENTINEL
from examples.mega_moe.layouts import FusedLayout, GmmLayout


def _pack_nz(nz, gmm, like):
    """Reorder NZ into [N256, K512, N128, K32, N16, 16, 16 bytes]."""
    full_columns, tail_columns = divmod(gmm.n, 256)
    full_windows, tail_k = divmod(gmm.k, 512)
    packed = like.clone()
    offset = 0
    for start, blocks, width in (
        (0, full_columns, 256),
        (full_columns * 256, bool(tail_columns), tail_columns),
    ):
        if not blocks:
            continue
        # All supported N tails are multiples of 64. This covers both a
        # short final half and a short K window without padding either.
        end = start + blocks * width
        tile = (
            nz[:, :, start // 16 : end // 16]
            .reshape(gmm.experts, gmm.k // 32, blocks, width // 16, 16, 16)
            .transpose(1, 2)
        )
        windows = []
        if full_windows:
            windows.append(_pack_windows(tile[:, :, : full_windows * 16], full_windows, 16, width))
        if tail_k:
            windows.append(_pack_windows(tile[:, :, full_windows * 16 :], 1, tail_k // 32, width))
        dest = packed[: gmm.experts, offset : offset + blocks * width * gmm.k // 2].view(
            gmm.experts, blocks, width * gmm.k // 2
        )
        pos = 0
        for window in windows:
            dest[:, :, pos : pos + window.shape[-1]] = window
            pos += window.shape[-1]
        offset += blocks * width * gmm.k // 2
    return packed


def _pack_windows(tile, windows, k_blocks, width):
    experts, n_blocks = tile.shape[:2]
    tile = tile.reshape(experts, n_blocks, windows, k_blocks, width // 16, 16, 16)
    if width % 128 == 0:
        return (
            tile.reshape(experts, n_blocks, windows, k_blocks, width // 128, 8, 16, 16)
            .transpose(3, 4)
            .reshape(experts, n_blocks, -1)
        )
    if width <= 128:
        return tile.reshape(experts, n_blocks, -1)
    # N192 consists of a full N128 panel and a compact N64 panel.
    return torch.cat([tile[..., :8, :, :].flatten(3), tile[..., 8:, :, :].flatten(3)], dim=-1).reshape(
        experts, n_blocks, -1
    )


def _pack_scale_blocks(scales, ordered, gmm):
    """Pack E8M0 scale pairs as [expert, N256, K64, N, 2]."""
    packed = scales.clone()
    full_panels, tail = divmod(gmm.n, 256)
    for first, panels, columns in (
        (0, full_panels, 256),
        (full_panels * 256, bool(tail), tail),
    ):
        if not panels:
            continue
        end = first + panels * columns
        packed[: gmm.experts, first * gmm.scale_groups : end * gmm.scale_groups] = (
            ordered[:, first:end]
            .reshape(gmm.experts, panels, columns, gmm.scale_groups // 2, 2)
            .transpose(2, 3)
            .reshape(gmm.experts, -1)
        )
    return packed


def prepare_nz_weights(data, scales, gmm: GmmLayout):
    """把 DeepEP 布局的权重转成 kernel 的 NZ 存储，并在末尾追加一行哨兵。

    ``data`` 是 FP4 E2M1 的 ``[E, N, K/2]`` 字节，``scales`` 是 E8M0 的 ``[E, N, K/64, 2]``。
    返回 ``(weights [E+1, weight_stride] Int8, scale_bytes [E+1, weight_scale_stride] UInt8)``。
    """
    experts = gmm.experts
    if tuple(data.shape) != (experts, gmm.n, gmm.k // 2) or tuple(scales.shape) != (experts, gmm.n, gmm.k // 64, 2):
        raise ValueError("FP4 weight/scale shapes must match [experts, N, K/2] and [experts, N, K/64, 2]")
    # DeepEP generates [expert, N, K/2]. DSL consumes [expert, K/32, N/16, 16, 16].
    data, scales = torch.as_tensor(data), torch.as_tensor(scales)
    if data.dtype not in (torch.uint8, torch.int8) or scales.dtype != torch.uint8:
        raise TypeError("FP4 weights must use byte storage and E8M0 scales must use uint8")
    packed = data.reshape(experts, gmm.n // 16, 16, gmm.k // 32, 16)
    weights = data.new_full((experts + 1, gmm.weight_stride), WEIGHT_SENTINEL, dtype=torch.int8)
    weights[:experts, : gmm.weight_bytes].reshape(experts, gmm.k // 32, gmm.n // 16, 16, 16).copy_(
        packed.permute(0, 3, 1, 2, 4).view(torch.int8)
    )
    scale_bytes = scales.new_full((experts + 1, gmm.weight_scale_stride), BYTE_SENTINEL)
    scale_bytes[:experts, : gmm.n * gmm.scale_groups] = scales.reshape(experts, -1)
    return weights, scale_bytes


def prepare_gmm1_weights(weights, scales, layout):
    """Interleave planar gate/up in 128-column halves, then pack the NZ bytes."""
    gmm = layout.gmm1
    pairs = layout.intermediate // 128
    nz = (
        weights[: gmm.experts, : gmm.weight_bytes]
        .reshape(gmm.experts, gmm.k // 32, 2, pairs, 8, 16, 16)
        .transpose(2, 3)
        .reshape(gmm.experts, gmm.k // 32, gmm.n // 16, 16, 16)
    )
    count = gmm.n * gmm.scale_groups
    paired_scales = (
        scales[: gmm.experts, :count]
        .reshape(gmm.experts, 2, pairs, 128, gmm.scale_groups)
        .transpose(1, 2)
        .reshape(gmm.experts, gmm.n, gmm.scale_groups)
    )
    return _pack_nz(nz, gmm, weights), _pack_scale_blocks(scales, paired_scales, gmm)


def prepare_gmm2_weights(weights, layout):
    """Pack planar GMM2 NZ weights."""
    gmm = layout.gmm2
    nz = weights[: gmm.experts, : gmm.weight_bytes].reshape(gmm.experts, gmm.k // 32, gmm.n // 16, 16, 16)
    return _pack_nz(nz, gmm, weights)


def prepare_gmm2_scales(scales, layout):
    """Pack GMM2 E8M0 scale pairs in N256 panels."""
    gmm = layout.gmm2
    ordered = scales[: gmm.experts, : gmm.n * gmm.scale_groups].reshape(gmm.experts, gmm.n, gmm.scale_groups)
    return _pack_scale_blocks(scales, ordered, gmm)


def prepare_shared_weights(l1_weights, l2_weights, layout):
    """Pack planar FP8 [S,N,K] into native NZ. Scales are E8M0 [S,N,K/64,2]."""
    if layout.num_shared_experts == 0 or l1_weights is None or l2_weights is None:
        raise ValueError("shared experts require both FP8 weight/scale pairs and a positive num_shared_experts")
    packed = []
    for pair, n, k in (
        (l1_weights, 2 * layout.intermediate, layout.hidden),
        (l2_weights, layout.hidden, layout.intermediate),
    ):
        w, s = pair
        experts = layout.num_shared_experts
        if w.dtype != torch.float8_e4m3fn or s.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
            raise TypeError("shared experts require FP8 E4M3FN weights and E8M0 scales")
        if tuple(w.shape) != (experts, n, k) or tuple(s.shape) != (experts, n, k // 64, 2):
            raise ValueError("shared weight/scale shapes must match num_shared_experts, hidden and intermediate")
        nz = w.view(torch.uint8).reshape(experts, n // 16, 16, k // 32, 32).permute(0, 3, 1, 2, 4)
        packed.extend(
            (nz.reshape(experts, n * k).contiguous(), s.view(torch.uint8).reshape(experts, n * k // 32).contiguous())
        )
    return tuple(packed)


@dataclass(frozen=True)
class MegaMoEWeights:
    """一次权重更新后准备好的全部专家权重，均为 kernel 读取的设备布局。"""

    weights: Any
    weight_scales: Any
    weight2: Any
    weight_scales2: Any
    # 共享专家的 (weight1, scale1, weight2, scale2)；没有共享专家时为 None。
    shared: tuple[Any, ...] | None = None

    def __post_init__(self):
        if self.shared is not None and len(self.shared) != 4:
            raise ValueError("shared weights must contain exactly four tensors (weight1, scale1, weight2, scale2)")

    def named_tensors(self):
        """按 launch 参数名依次给出 ``(name, tensor)``；共享专家的 tensor 以 ``shared_`` 开头。"""
        for name, tensor in (
            ("weights", self.weights),
            ("weight_scales", self.weight_scales),
            ("weight2", self.weight2),
            ("weight_scales2", self.weight_scales2),
        ):
            yield name, tensor
        if self.shared is not None:
            for name, tensor in zip(("weight1", "scale1", "weight2", "scale2"), self.shared, strict=True):
                yield f"shared_{name}", tensor


def _routed_nz(weights, scales, gmm):
    if weights.ndim == 3:
        return prepare_nz_weights(weights, scales, gmm)
    if tuple(weights.shape) != (gmm.experts + 1, gmm.weight_stride) or tuple(scales.shape) != (
        gmm.experts + 1,
        gmm.weight_scale_stride,
    ):
        raise ValueError("expected DeepEP FP4 weight/scale bytes or the output of prepare_nz_weights")
    if weights.dtype != torch.int8 or scales.dtype != torch.uint8:
        raise TypeError("NZ weights must use int8 and E8M0 scales must use uint8")
    return weights, scales


def pack_weights(layout: FusedLayout, weights, weight_scales, weight2, weight_scales2, shared_l1=None, shared_l2=None):
    """Pack DeepEP FP4/E8M0 bytes or pairs already converted by prepare_nz_weights.

    Each shared layer, if enabled, is a planar FP8/E8M0 (weight, scale) pair.
    """
    if not layout.num_shared_experts and (shared_l1 is not None or shared_l2 is not None):
        raise ValueError("shared weights must be omitted when num_shared_experts is zero")
    weights, weight_scales = _routed_nz(weights, weight_scales, layout.gmm1)
    weight2, weight_scales2 = _routed_nz(weight2, weight_scales2, layout.gmm2)
    packed = MegaMoEWeights(
        *prepare_gmm1_weights(weights, weight_scales, layout),
        prepare_gmm2_weights(weight2, layout),
        prepare_gmm2_scales(weight_scales2, layout),
    )
    if layout.num_shared_experts:
        return replace(packed, shared=prepare_shared_weights(shared_l1, shared_l2, layout))
    return packed
