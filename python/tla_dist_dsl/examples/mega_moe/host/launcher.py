# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MegaMoE 的 host 启动器：进程组、SHMEM 运行时、对称窗口、工作区、编译与 launch。"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

from catccos import tla_dist
from examples.common.shmem_utils import check_shmem
from examples.mega_moe.constants import COMPILE_OPTIONS
from examples.mega_moe.host.tensor_utils import create_tla_tensor, get_block_num
from examples.mega_moe.host.workspace import (
    KEPT_ACROSS_LAUNCHES,
    SHARED_NAMES,
    SYMMETRIC_NAMES,
    initialize_workspace,
    poison_sentinels,
    symmetric_bytes,
    workspace_specs,
)
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.protocol import sync_words
from examples.mega_moe.shared_experts import SharedExpertTensors

DEFAULT_HEAP_SIZE = 1 << 28


def compile_kernel(kernel, *args, cache_dir=None, force_recompile=False):
    """使用指定的缓存目录和 MegaMoE 编译选项编译 kernel。"""
    from catlass import bc_compile

    env = {"CATLASS_DSL_FORCE_RECOMPILE": "1" if force_recompile else "0"}
    if cache_dir is not None:
        env["CATLASS_DSL_CACHE_DIR"] = str(cache_dir)
    with patch.dict(os.environ, env):
        bc_compile.init()
        return tla_dist.compile(kernel, *args, **COMPILE_OPTIONS)


@dataclass(frozen=True)
class MegaMoEInputs:
    """本卡一次 launch 的输入。"""

    data_bytes: Any  # UInt8 [B, hidden]，预先量化的 FP8 E4M3 字节。
    scale_bytes: Any  # UInt8 [B, ceil(hidden / 32)]，每 32 个元素一个 E8M0。
    topk_ids: Any  # Int32 [B * topk] 或 [B, topk]，按 token、slot 排列的全局专家 ID。
    topk_weights: Any  # Float32 [B, topk]，已归一化的路由权重。


class MegaMoELauncher:
    """持有一个 rank 的 MegaMoE 运行环境：SHMEM 运行时、对称窗口、工作区和编译产物。

    所有 rank 必须使用相同的布局、分核数、堆大小和首次 epoch，并以相同顺序启动。
    在本 rank 的同一设备 stream 上更新输入、启动及读取输出。
    ``initial_epoch`` 是首次 launch 的握手 epoch：它写进 ``rank_sync`` 的初值，须与 kernel 首次使用的 epoch 一致。典型用法::

        with MegaMoELauncher(layout, block_num=-1) as launcher:
            launcher.set_inputs(MegaMoEInputs(...))
            launcher.set_weights(weights)
            launcher.launch()
            output = launcher.tensors["output"]
    """

    def __init__(
        self,
        layout,
        *,
        block_num: int = -1,
        heap_size: int = DEFAULT_HEAP_SIZE,
        cache_dir=None,
        force_recompile: bool = False,
        device: int | None = None,
        initial_epoch: int = 0x81,
    ):
        import torch
        import torch.distributed as dist
        import torch_npu  # noqa: F401

        self._layout = layout
        self._rank = int(os.environ.get("RANK", "0"))
        self._world = layout.world
        self._device = int(os.environ.get("LOCAL_RANK", str(0 if device is None else device)))
        self._cache_dir = cache_dir
        self._force_recompile = force_recompile
        self._shmem_cleanup = None
        self._grouped = False
        self._launched = False
        self._tensors: dict[str, Any] = {}
        self._artifact = None
        self._views = None
        self._shared = None
        torch.npu.set_device(self._device)
        self.workers = get_block_num(block_num, self._device)
        if layout.aiv_jobs != self.workers * 2:
            raise ValueError(
                f"layout.aiv_jobs={layout.aiv_jobs} must equal 2 * workers={2 * self.workers}; "
                "build the layout with mega_moe_layout(workers=...)"
            )
        launched = os.environ.get("WORLD_SIZE")
        if launched is not None and int(launched) != self._world:
            raise ValueError(f"layout.world={self._world} must equal WORLD_SIZE={launched}")
        if not 0 <= self._rank < self._world:
            raise ValueError(f"rank must be in [0, world_size), got {self._rank}/{self._world}")
        try:
            if self._world > 1:
                dist.init_process_group("gloo")
                self._grouped = True
                configs = [None] * self._world
                dist.all_gather_object(configs, (layout, self.workers, heap_size, initial_epoch))
                if any(config != configs[0] for config in configs):
                    raise ValueError("all ranks must use the same layout, block_num, heap_size and initial_epoch")

            if (
                isinstance(initial_epoch, bool)
                or not isinstance(initial_epoch, int)
                or not 0x80 <= initial_epoch <= 0xFF
            ):
                raise ValueError("initial_epoch must be an integer in 0x80..0xff")
            needed = symmetric_bytes(layout, self.workers)
            if heap_size < needed:
                raise ValueError(f"heap_size={heap_size} is smaller than the {needed} bytes of symmetric windows")

            import shmem

            check_shmem(shmem.set_conf_store_tls(False, ""), "set_conf_store_tls")
            uid = shmem.aclshmem_get_unique_id() if self._rank == 0 else None
            if self._grouped:
                objects = [uid]
                dist.broadcast_object_list(objects, src=0)
                uid = objects[0]
            check_shmem(
                shmem.aclshmem_init_using_unique_id(self._rank, self._world, heap_size, uid),
                "aclshmem_init_using_unique_id",
            )
            # 即使只分配了部分窗口，也按分配的逆序释放，最后再关闭 SHMEM。
            self._shmem_cleanup = ExitStack()
            self._shmem_cleanup.callback(lambda: check_shmem(shmem.aclshmem_finalize(), "aclshmem_finalize"))
            # 所有 rank 使用相同顺序、shape 和 dtype 分配五个对称窗口。
            self._workspace_specs = workspace_specs(layout, self.workers)
            for name, (shape, dtype, _) in self._workspace_specs.items():
                if name in SYMMETRIC_NAMES:
                    self._tensors[name] = shmem.aclshmem_create_tensor(shape, dtype=dtype, device_id=self._device)
                    self._shmem_cleanup.callback(shmem.aclshmem_free_tensor, self._tensors[name])
                else:
                    self._tensors[name] = torch.empty(shape, dtype=dtype, device=f"npu:{self._device}")
            initialize_workspace(self._tensors, self._workspace_specs, layout, self.workers, initial_epoch)
            for name, (shape, dtype) in operand_specs(layout).items():
                self._tensors[name] = torch.empty(shape, dtype=dtype, device=f"npu:{self._device}")
        except BaseException:
            self.close()
            raise

    @property
    def layout(self):
        return self._layout

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world(self) -> int:
        return self._world

    @property
    def tensors(self) -> dict[str, Any]:
        """kernel 参数与中间结果所在的设备 tensor，名称与 ``mega_moe.TENSOR_NAMES`` 一致。"""
        return self._tensors

    def reset_workspace(self) -> None:
        """恢复工作区初值并保留握手状态。所有 rank 完成上次 launch 后才能调用。"""
        buffers = {name: self._tensors[name] for name in self._workspace_specs if name not in KEPT_ACROSS_LAUNCHES}
        initialize_workspace(buffers, self._workspace_specs, self._layout, self.workers)

    def poison_sentinels(self) -> None:
        """功能回归用：给就绪计数和可能被裁剪的槽写入哨兵，launch 后检查它们是否被正确重置。"""
        poison_sentinels(self._tensors, self._layout, self.workers)

    def set_inputs(self, inputs: MegaMoEInputs) -> None:
        """拷入本卡这一轮的输入。"""
        _validate_topk_ids(inputs.topk_ids, self._layout)
        self._copy("data_bytes", inputs.data_bytes)
        self._copy("scale_bytes", inputs.scale_bytes)
        self._copy("topk_ids", inputs.topk_ids.reshape(-1))
        self._copy("topk_weights", inputs.topk_weights)

    def set_weights(self, weights) -> None:
        """拷入 :func:`examples.mega_moe.host.weights.pack_weights` 的结果；每次权重更新后调用一次。"""
        if (weights.shared is not None) != bool(self._layout.num_shared_experts):
            raise ValueError("packed weights must match the layout's shared expert configuration")
        for name, tensor in weights.named_tensors():
            self._copy(name, tensor)

    def _copy(self, name: str, value) -> None:
        target = self._tensors[name]
        if tuple(value.shape) != tuple(target.shape) or value.dtype != target.dtype:
            raise ValueError(
                f"{name} must be {tuple(target.shape)} {target.dtype}, got {tuple(value.shape)} {value.dtype}"
            )
        target.copy_(value)

    def kernel_args(self):
        """按当前 kernel ABI 返回路由张量、rank、layout 和共享专家参数。"""
        import torch
        from catlass import tla

        if self._views is None:
            from examples.mega_moe.mega_moe import TENSOR_NAMES

            shared = None
            if self._layout.num_shared_experts:
                shared = SharedExpertTensors(
                    **{name: create_tla_tensor(self._tensors[f"shared_{name}"]) for name in SHARED_NAMES}
                )
            # 编译可以早于 set_inputs，路由值在每次 set_inputs 时校验。
            _validate_launch_buffers(self._tensors, self._layout, self.workers, shared=shared)
            self._views = tuple(
                create_tla_tensor(self._tensors[name].view(torch.int32) if name == "packed" else self._tensors[name])
                for name in TENSOR_NAMES
            )
            self._shared = shared
        return (*self._views, tla.Int32(self._rank), self._layout, self._shared)

    def compile(self):
        """编译当前布局的 kernel；同一启动器只编译一次。"""
        if self._artifact is None:
            from examples.mega_moe.mega_moe import mega_moe

            # 各 rank 并行编译，缓存目录必须按 rank 分开。
            cache_dir = None if self._cache_dir is None else Path(self._cache_dir) / f"rank_{self._rank}"
            self._artifact = compile_kernel(
                mega_moe,
                *self.kernel_args(),
                cache_dir=cache_dir,
                force_recompile=self._force_recompile,
            )
        return self._artifact

    def launch(self):
        """启动一次 MegaMoE；kernel 自行重置 ready 计数并推进 ``rank_sync``。"""
        artifact = self.compile()
        if self._grouped and not self._launched:
            import torch
            import torch.distributed as dist

            # Peer writes into rank_sync must follow every rank's device-side initialization.
            torch.npu.synchronize(self._device)
            dist.barrier()
        artifact(*self.kernel_args(), block_num=self.workers)
        self._launched = True

    def close(self) -> None:
        """释放对称窗口、SHMEM 运行时和进程组。"""
        cleanup, self._shmem_cleanup = self._shmem_cleanup, None
        try:
            if cleanup is not None:
                import torch

                try:
                    torch.npu.synchronize(self._device)
                finally:
                    cleanup.close()
        finally:
            self._tensors = {}
            self._views = None
            self._shared = None
            self._artifact = None
            if self._grouped:
                self._grouped = False
                import torch.distributed as dist

                dist.destroy_process_group()

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def operand_specs(layout) -> dict[str, tuple[tuple[int, ...], Any]]:
    """输入和权重的 ``(shape, dtype)``，形状由 layout 决定。

    也是 :meth:`MegaMoELauncher.set_inputs` 与 :meth:`MegaMoELauncher.set_weights` 接受的形状。
    """
    import torch

    d, first, second = layout.dispatch, layout.gmm1, layout.gmm2
    experts = d.experts_per_rank + 1
    specs = {
        "data_bytes": ((layout.tokens, d.hidden), torch.uint8),
        "scale_bytes": ((layout.tokens, d.scale_bytes), torch.uint8),
        "topk_ids": ((layout.tokens * d.topk,), torch.int32),
        "topk_weights": ((layout.tokens, d.topk), torch.float32),
        "weights": ((experts, first.weight_stride), torch.int8),
        "weight_scales": ((experts, first.weight_scale_stride), torch.uint8),
        "weight2": ((experts, second.weight_stride), torch.int8),
        "weight_scales2": ((experts, second.weight_scale_stride), torch.uint8),
    }
    if layout.num_shared_experts:
        count = layout.num_shared_experts
        layers = ((2 * layout.intermediate, layout.hidden), (layout.hidden, layout.intermediate))
        for index, (n, k) in enumerate(layers):
            specs[f"shared_weight{index + 1}"] = ((count, n * k), torch.uint8)
            specs[f"shared_scale{index + 1}"] = ((count, n * k // 32), torch.uint8)
    return specs


def _validate_topk_ids(ids, layout: FusedLayout) -> None:
    """Route 的每个 UB 槽按每个 token 至多命中同一专家一次分配。"""
    import torch

    tokens, topk = layout.tokens, layout.topk
    if ids.dtype != torch.int32:
        raise TypeError(f"topk_ids must use {torch.int32} storage, got {ids.dtype}")
    if tuple(ids.shape) not in ((tokens * topk,), (tokens, topk)):
        raise ValueError(f"topk_ids must have shape {(tokens * topk,)} or {(tokens, topk)}, got {tuple(ids.shape)}")
    ids = ids.cpu().reshape(tokens, topk)
    experts = layout.world * layout.experts_per_rank
    if ((ids < 0) | (ids >= experts)).any():
        raise ValueError(f"topk_ids must be in [0, {experts})")
    if topk > 1:
        ordered = ids.sort(dim=1).values
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("topk_ids must be distinct within each token")


def validate_launch_inputs(
    tensors,
    layout: FusedLayout,
    block_num: int,
    *,
    shared: SharedExpertTensors | None = None,
) -> None:
    """Validate routed PyTorch tensors, shared experts, and block count before launch."""
    _validate_launch_buffers(tensors, layout, block_num, shared=shared)
    _validate_topk_ids(tensors["topk_ids"], layout)


def _validate_launch_buffers(tensors, layout, block_num, *, shared):
    import torch

    if layout.num_shared_experts > 0 and shared is None:
        raise ValueError("shared expert weights and workspace are required when num_shared_experts is positive")
    if layout.num_shared_experts == 0 and shared is not None:
        raise ValueError("shared must be None when num_shared_experts is zero")

    if isinstance(block_num, bool) or not isinstance(block_num, int) or block_num <= 0:
        raise ValueError("block_num must be a positive integer")
    if 2 * block_num != layout.aiv_jobs:
        raise ValueError(f"2 * block_num must equal layout.aiv_jobs ({layout.aiv_jobs}), got {2 * block_num}")

    specs = operand_specs(layout)
    for name in ("data_bytes", "scale_bytes", "topk_ids", "topk_weights"):
        shape, dtype = specs[name]
        tensor = tensors[name]
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must use {dtype} storage, got {tensor.dtype}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")

    # These buffers are read via flat pointer offsets.
    for name in ("topk_ids", "topk_weights", "rank_sync"):
        if not tensors[name].is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    rank_sync = tensors["rank_sync"]
    if rank_sync.dtype != torch.int32:
        raise TypeError(f"rank_sync must use {torch.int32} storage, got {rank_sync.dtype}")
    required_words = sync_words(layout.aiv_jobs)
    if rank_sync.numel() < required_words:
        raise ValueError(f"rank_sync must contain at least {required_words} Int32 elements, got {rank_sync.numel()}")


def run_from_tensors(
    layout,
    inputs: MegaMoEInputs,
    weights,
    *,
    block_num: int = -1,
    heap_size: int = DEFAULT_HEAP_SIZE,
    cache_dir=None,
    force_recompile: bool = False,
    device: int | None = None,
    initial_epoch: int = 0x81,
):
    """编译并启动一次 MegaMoE，返回本卡 ``[B, hidden]`` 的 BF16 输出（在设备上）。"""
    import torch

    with MegaMoELauncher(
        layout,
        block_num=block_num,
        heap_size=heap_size,
        cache_dir=cache_dir,
        force_recompile=force_recompile,
        device=device,
        initial_epoch=initial_epoch,
    ) as launcher:
        launcher.set_inputs(inputs)
        launcher.set_weights(weights)
        launcher.launch()
        torch.npu.synchronize()
        return launcher.tensors["output"][: layout.tokens].clone()
