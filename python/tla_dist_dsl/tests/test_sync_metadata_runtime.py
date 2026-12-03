# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU contracts using the real pinned metadata model; no SDK/device claim."""

import ast
import importlib.util
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def metadata(monkeypatch):
    parent = ModuleType("catlass")
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, "catlass", parent)
    upstream = _load(
        "catlass.compiler_metadata", ROOT.parents[1] / "3rdparty/catlass/python/tla_dsl/catlass/compiler_metadata.py"
    )
    monkeypatch.setitem(sys.modules, "catlass.compiler_metadata", upstream)
    contract = ModuleType("_sync_contract_parent")
    contract.__path__ = [str(ROOT / "catccos/tla_dist")]
    monkeypatch.setitem(sys.modules, contract.__name__, contract)
    own = _load("_sync_contract_parent._sync_metadata", ROOT / "catccos/tla_dist/_sync_metadata.py")
    return upstream, own


def test_structured_single_side_round_trip(metadata):
    upstream, own = metadata
    original = own.SyncKernelRuntimeMetadata("logical", kernel_mode=own.SINGLE_MIX_AIV, collective_transports=("auto",))
    original.validate()
    restored = own.parse_runtime_metadata(original.to_dict())
    assert restored == original and not restored.is_mixed
    assert restored.aiv_subblock_count == 1 and restored.entrypoint == "logical"
    with pytest.raises(ValueError, match="missing or unknown runtime metadata fields"):
        upstream.KernelRuntimeMetadata.from_dict(original.to_dict())


class TransportText(str):
    pass


class MaskedTransportText(str):
    @property
    def __class__(self):
        return str


class TransportEnum(str, Enum):
    AUTO = "auto"


class MetadataInt(int):
    pass


@pytest.mark.parametrize("field", ["sync_state_abi", "sync_state_tail_bytes"])
@pytest.mark.parametrize("value", [False, MetadataInt(0)])
def test_internal_state_metadata_requires_plain_int(metadata, field, value):
    _, own = metadata
    item = own.SyncKernelRuntimeMetadata("logical", **{field: value})
    with pytest.raises(ValueError, match="invalid internal synchronization state ABI"):
        item.validate()


@pytest.mark.parametrize("value", [TransportText("auto"), MaskedTransportText("auto"), TransportEnum.AUTO])
def test_collective_metadata_requires_plain_transport_strings(metadata, value):
    _, own = metadata
    item = own.SyncKernelRuntimeMetadata("logical", kernel_mode=own.SINGLE_MIX_AIV, collective_transports=(value,))
    with pytest.raises(ValueError, match="invalid collective transport/state metadata"):
        item.validate()


@pytest.mark.parametrize("change", [{"aiv_subblock_count": 2}, {"schema_version": 1}, {"unexpected": 1}])
def test_single_side_stale_metadata_rejected(metadata, change):
    _, own = metadata
    data = own.SyncKernelRuntimeMetadata(
        "logical", kernel_mode=own.SINGLE_MIX_AIV, collective_transports=("auto",)
    ).to_dict()
    with pytest.raises(ValueError):
        own.parse_runtime_metadata({**data, **change})


def test_normal_and_paired_metadata_unchanged(metadata):
    upstream, own = metadata
    for mode, count in [("aiv", 1), ("aic", 1), ("mix", 2)]:
        original = upstream.KernelRuntimeMetadata("logical", kernel_mode=mode, aiv_subblock_count=count)
        assert own.parse_runtime_metadata(original.to_dict()) == original


@pytest.fixture
def runtime(monkeypatch):
    source = ROOT / "catccos/tla_dist/_sync_runtime.py"
    tree = ast.parse(source.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.level)]
    scope = {
        "current_context": lambda: 123,
        "SINGLE_MIX_AIV": "mix_aiv_1_0",
        "AIV_MTE": "aiv_mte_sync",
        "PAIRED_MTE": {"mix_mte_1_1": 1, "mix_mte_1_2": 2},
        "SYNC_MODES": {"aiv_mte_sync", "mix_aiv_1_0", "mix_mte_1_1", "mix_mte_1_2"},
    }
    exec(compile(tree, str(source), "exec"), scope)
    calls = []
    ascend = ModuleType("catlass.base_dsl.runtime.ascend")
    ascend._launch_config = lambda size: [{"id": 2, "value": size}] if size else []
    ascend.check_acl_errors = lambda status, where: calls.append((status, where))
    stream = ModuleType("catlass.base_dsl.runtime.ascend_stream_adapter")
    stream.current_device = lambda: 3
    execution = ModuleType("catlass.execution")
    execution.TlaUnsupportedAbiError = ValueError
    execution.TlaRuntimeUnavailableError = RuntimeError
    execution.load_binary = lambda **kw: calls.append(("load", kw)) or (1, 7)
    execution.launch_kernel = lambda **kw: calls.append(("normal_launch", kw))
    catlass = ModuleType("catlass")
    catlass.execution = execution
    for name, module in [
        ("catlass", catlass),
        ("catlass.execution", execution),
        ("catlass.base_dsl.runtime.ascend", ascend),
        ("catlass.base_dsl.runtime.ascend_stream_adapter", stream),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    acl = ModuleType("acl")
    acl.rt = SimpleNamespace(launch_kernel_with_host_args=lambda *args: calls.append(("acl_launch", args)) or 0)
    monkeypatch.setitem(sys.modules, "acl", acl)
    scope["resident_block_limit"] = lambda device, **kwargs: 4
    return scope, execution, calls


def test_exact_load_dispatch_and_other_handle_transparency(runtime):
    scope, execution, calls = runtime
    scope["install"]()
    execution.load_binary(kernel_mode="mix_aiv_1_0", entrypoint="logical", kernel_binary_path=Path("k.o"))
    assert calls[-1][1]["kernel_mode"] == "mix" and calls[-1][1]["entrypoint"] == "logical"
    execution.launch_kernel(function_handle=8, device_id=3)
    assert calls[-1][0] == "normal_launch"
    # A reused native handle loaded as a normal kernel must lose AUTO dispatch.
    execution.load_binary(kernel_mode="aiv", entrypoint="other", kernel_binary_path=Path("x.o"))
    execution.launch_kernel(function_handle=7, device_id=3)
    assert calls[-1][0] == "normal_launch"


def test_batch_launch_preserves_dynamic_ub_and_survives_failure(runtime):
    scope, execution, calls = runtime
    scope["install"]()
    execution.load_binary(kernel_mode="mix_aiv_1_0", entrypoint="logical", kernel_binary_path=Path("k.o"))
    kwargs = dict(function_handle=7, device_id=3, block_num=4, stream=9, payload=b"abcdefgh", dyn_ubuf_bytes=64)
    execution.launch_kernel(**kwargs)
    args = next(item[1] for item in calls if item[0] == "acl_launch")
    assert args[3] == [{"id": 2, "value": 64}, {"id": 1, "value": 1}]
    with pytest.raises(ValueError, match="resident vector limit"):
        execution.launch_kernel(**{**kwargs, "block_num": 5})
    execution.launch_kernel(function_handle=8, device_id=3)
    assert calls[-1][0] == "normal_launch"


@pytest.mark.parametrize("blocks", [0, -1, True])
def test_invalid_auto_launch_rejected_before_acl(runtime, blocks):
    scope, _, calls = runtime
    with pytest.raises(ValueError, match="positive integer"):
        scope["launch_sync_kernel"](function_handle=7, device_id=3, block_num=blocks, payload=b"", stream=0)
    assert not calls


def test_mte_pure_aiv_limit_without_changing_vector_load_or_config(runtime):
    scope, execution, calls = runtime
    scope["install"]()
    execution.load_binary(kernel_mode="aiv_mte_sync", entrypoint="logical", kernel_binary_path=Path("k.o"))
    assert calls[-1][1]["kernel_mode"] == "aiv"
    args = dict(function_handle=7, device_id=3, block_num=4, stream=0, payload=b"abcdefgh", dyn_ubuf_bytes=64)
    execution.launch_kernel(**args)
    launched = next(item[1] for item in calls if item[0] == "acl_launch")
    assert launched[3] == [{"id": 2, "value": 64}]
    with pytest.raises(ValueError, match="resident vector limit"):
        execution.launch_kernel(**{**args, "block_num": 5})
    execution.launch_kernel(function_handle=8, device_id=3, block_num=10000)
    assert calls[-1][0] == "normal_launch"


@pytest.mark.parametrize("mode,ratio", [("aiv_mte_sync", 1), ("mix_mte_1_1", 1), ("mix_mte_1_2", 2)])
def test_mte_launch_metadata_retains_actual_ratio(metadata, mode, ratio):
    _, own = metadata
    value = own.SyncKernelRuntimeMetadata(
        "logical", kernel_mode=mode, aiv_subblock_count=ratio, collective_transports=("mte",)
    )
    restored = own.parse_runtime_metadata(value.to_dict())
    assert restored == value
    assert restored.is_mixed == (mode != "aiv_mte_sync")
    with pytest.raises(ValueError):
        own.parse_runtime_metadata({**value.to_dict(), "aiv_subblock_count": 2 if ratio == 1 else 1})


@pytest.mark.parametrize("mode", ["mix_aiv_1_0", "mix_mte_1_1", "mix_mte_1_2"])
def test_udma_state_metadata_round_trip(metadata, mode):
    _, own = metadata
    value = own.SyncKernelRuntimeMetadata(
        "logical",
        kernel_mode=mode,
        aiv_subblock_count=2 if mode.endswith("1_2") else 1,
        sync_state_abi=1,
        sync_state_tail_bytes=8,
        collective_transports=("mte", "udma"),
    )
    restored = own.parse_runtime_metadata(value.to_dict())
    assert restored == value
    for change in ({"sync_state_abi": 0}, {"sync_state_tail_bytes": 16}, {"collective_transports": ["udma", "mte"]}):
        with pytest.raises(ValueError):
            own.parse_runtime_metadata({**value.to_dict(), **change})


def test_loaded_collective_handle_rejects_another_context(runtime):
    scope, execution, _ = runtime
    scope["install"]()
    execution.load_binary(kernel_mode="mix_aiv_1_0", entrypoint="logical", kernel_binary_path=Path("k.o"))
    scope["current_context"] = lambda: 456
    with pytest.raises(ValueError, match="another ACL context"):
        execution.launch_kernel(function_handle=7, device_id=3)


@pytest.mark.parametrize(
    "mode,transports,state",
    [
        ("aic", ("udma",), 1),
        ("aiv", ("udma",), 1),
        ("mix", ("udma",), 1),
        ("aiv_mte_sync", ("udma",), 1),
        ("aiv_mte_sync", ("rdma",), 0),
        ("mix_mte_1_2", ("auto",), 0),
        ("mix_aiv_1_0", (), 0),
    ],
)
def test_collective_metadata_cannot_bypass_its_launch_carrier(metadata, mode, transports, state):
    _, own = metadata
    item = own.SyncKernelRuntimeMetadata(
        "logical",
        kernel_mode=mode,
        aiv_subblock_count=2 if mode in ("mix", "mix_mte_1_2") else 1,
        sync_state_abi=state,
        sync_state_tail_bytes=8 if state else 0,
        collective_transports=transports,
    )
    with pytest.raises(ValueError):
        own.parse_runtime_metadata(item.to_dict())
