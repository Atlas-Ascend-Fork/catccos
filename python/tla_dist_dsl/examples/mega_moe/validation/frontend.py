# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""前半段输入构造与验证；生产算子位于 examples.mega_moe。"""

from catlass import tla

from catccos import tla_dist  # noqa: F401
from examples.mega_moe import schedule  # noqa: F401 - host entry points use this module
from examples.mega_moe.constants import (
    BYTE_SENTINEL,
    COMPILE_OPTIONS,  # noqa: F401
    OUTPUT_SENTINEL,
    SENTINEL,
)
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import dispatch_reference as reference

TENSOR_NAMES = (
    "x_bytes",
    "scale_bytes",
    "topk_ids",
    "packed",
    "counts",
    "expert_counts",
    "routes",
    "prefix",
    "count_ready",
    "data",
    "scales",
    "metadata",
    "dispatch_ready",
    "weights",
    "weight_scales",
    "gate_up",
    "gmm1_ready",
    "activation",
    "activation_ready",
)


def _validate_launch(workers: int, epoch: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer (AIC groups)")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or not 0x80 <= epoch <= 0xFF:
        raise ValueError("epoch must be an integer in 0x80..0xff")


def _fake_args(layout: FusedLayout, workers: int = 3, epoch: int = 0x80):
    _validate_launch(workers, epoch)
    d = layout.dispatch

    def tensor(dtype, rows, cols):
        return tla.make_fake_tensor(
            dtype,
            (rows, cols),
            (cols, 1),
            origin_shape=(rows, cols),
            coord=(0, 0),
            layout_tag=tla.arch.RowMajor,
        ).mark_layout_dynamic()

    return (
        tensor(tla.UInt8, layout.tokens, d.hidden),
        tensor(tla.UInt8, layout.tokens, d.scale_bytes),
        tensor(tla.Int32, 1, layout.tokens * d.topk),
        tensor(tla.Int32, d.capacity, d.record_bytes // 4),
        tensor(tla.Int32, *d.count_shape),
        tensor(tla.Int32, workers, d.expert_stride),
        tensor(tla.Int32, d.route_rows, d.slot_elements),
        tensor(tla.Int32, workers, d.prefix_stride),
        tensor(tla.Int32, workers, d.ready_words),
        tensor(tla.UInt8, d.output_rows, d.hidden),
        tensor(tla.UInt8, d.output_rows, d.output_scale_bytes),
        tensor(tla.Int32, d.output_rows, 8),
        tensor(tla.Int32, d.experts_per_rank + 1, d.ready_stride),
        tensor(tla.Int8, d.experts_per_rank + 1, layout.gmm1.weight_stride),
        tensor(tla.UInt8, d.experts_per_rank + 1, layout.gmm1.weight_scale_stride),
        tensor(tla.BFloat16, d.output_rows, 2 * layout.intermediate),
        tensor(tla.Int32, workers + 1, d.ready_words),
        tensor(tla.BFloat16, d.output_rows, layout.intermediate),
        tensor(tla.Int32, d.experts_per_rank + 1, d.ready_stride),
        tla.Int32(0),
        tla.Int32(epoch),
        layout,
    )


def _initial_workspace(layout: FusedLayout, workers: int):
    """初始化工作区，仅将有效计数器清零。"""
    import torch

    _validate_launch(workers, 0x80)
    d = layout.dispatch
    shapes = {
        "packed": (d.capacity, d.record_bytes),
        "counts": d.count_shape,
        "expert_counts": (workers, d.expert_stride),
        "routes": (d.route_rows, d.slot_elements),
        "prefix": (workers, d.prefix_stride),
        "count_ready": (workers, d.ready_words),
        "data": (d.output_rows, d.hidden),
        "scales": (d.output_rows, d.output_scale_bytes),
        "metadata": (d.output_rows, 8),
        "dispatch_ready": (d.experts_per_rank + 1, d.ready_stride),
        "gate_up": (d.output_rows, 2 * layout.intermediate),
        "gmm1_ready": (workers + 1, d.ready_words),
        "activation": (d.output_rows, layout.intermediate),
        "activation_ready": (d.experts_per_rank + 1, d.ready_stride),
    }
    workspace = {}
    for name, shape in shapes.items():
        if name in ("packed", "data", "scales"):
            value, dtype = BYTE_SENTINEL, torch.uint8
        elif name in ("gate_up", "activation"):
            value, dtype = OUTPUT_SENTINEL, torch.bfloat16
        else:
            value, dtype = SENTINEL, torch.int32
        workspace[name] = torch.full(shape, value, dtype=dtype)
    # A signed sentinel can share a valid epoch byte. Start live count
    # slots at zero and keep sentinels only in padding and guard rows.
    if d.decode:
        workspace["counts"][: d.world, : d.experts_per_rank] = 0
    else:
        workspace["counts"][: d.experts_per_rank] = 0
    workspace["count_ready"][:] = 0
    workspace["gmm1_ready"][:workers, :] = 0
    for name in ("dispatch_ready", "activation_ready"):
        workspace[name][: d.experts_per_rank, : d.ready_tiles * d.ready_words] = 0
    return workspace


def _check_outputs(actual, gold, inputs, layout):
    import torch

    total = sum(gold["expert_rows"])
    d = layout.dispatch
    # DataCopyPad(false) 的记录 padding 无数值语义；与 C++ 一样只约束有效载荷。
    if not torch.equal(actual["packed"][: layout.tokens, : d.hidden], gold["packed"][: layout.tokens, : d.hidden]):
        raise AssertionError("packed token data mismatch")
    if not torch.equal(
        actual["packed"][: layout.tokens, d.data_bytes : d.data_bytes + d.scale_bytes],
        gold["packed"][: layout.tokens, d.data_bytes : d.data_bytes + d.scale_bytes],
    ):
        raise AssertionError("packed scales mismatch")
    if not torch.equal(actual["packed"][layout.tokens :], gold["packed"][layout.tokens :]):
        raise AssertionError("packed capacity sentinel mismatch")
    for name in (
        "counts",
        "expert_counts",
        "routes",
        "prefix",
        "count_ready",
        "data",
        "scales",
        "gmm1_ready",
        "activation_ready",
    ):
        if not torch.equal(actual[name], gold[name]):
            mismatch = actual[name] != gold[name]
            raise AssertionError(
                f"{name} or sentinel mismatch: positions={mismatch.nonzero()[:8].tolist()}, "
                f"actual={actual[name][mismatch][:8].tolist()}, expected={gold[name][mismatch][:8].tolist()}"
            )
    if not torch.equal(actual["dispatch_ready"], gold["ready"]):
        raise AssertionError("dispatch_ready mismatch")
    if not torch.equal(actual["metadata"][:total, :3], gold["metadata"][:total, :3]):
        raise AssertionError("dispatch metadata mismatch")
    if not torch.equal(actual["metadata"][total:], gold["metadata"][total:]):
        raise AssertionError("metadata sentinel overwritten")
    for name, expected in inputs.items():
        if not torch.equal(actual[name], expected):
            raise AssertionError(f"input {name} modified")
    torch.testing.assert_close(actual["gate_up"][:total], gold["gate_up"][:total], rtol=0.016, atol=0.5)
    gate_up = actual["gate_up"][:total]
    if layout.decode:
        gate_up = gate_up.reshape(total, layout.intermediate // 128, 2, 128)
        gate_up = gate_up.transpose(1, 2).reshape(total, 2 * layout.intermediate)
    epilogue = reference.reference_swiglu(gate_up, layout.clamp_limit)
    torch.testing.assert_close(actual["activation"][:total], epilogue, rtol=0.008, atol=0.0078125)
    # CPU/设备 GEMM 舍入可能不同，SwiGLU 校验使用设备 BF16 gate/up。
    for name in ("gate_up", "activation"):
        if not torch.equal(actual[name][total:], gold[name][total:]):
            raise AssertionError(f"{name} sentinel overwritten")


def _to_tla(tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor).mark_layout_dynamic()
