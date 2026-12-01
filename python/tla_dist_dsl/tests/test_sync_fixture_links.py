# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the real standalone acceptance fixtures, with real SDK linking."""

from pathlib import Path
import pytest
import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla
from catccos import tla_dist
from catccos.tla_dist.compiler import _execution
from catccos.tla_dist.params import SyncTransport
from end_to_end import test_sync as common
from end_to_end import test_sync_udma as network
from end_to_end import test_remote_copy_udma as udma


def tensor(dtype=tla.Float32, shape=(1, 256)):
    return tla.make_fake_tensor(
        dtype,
        shape,
        (shape[-1], 1) if len(shape) == 2 else (1,),
        addrspace=tla.AddressSpace.gm,
        origin_shape=shape,
        coord=(0,) * len(shape),
        layout_tag=tla.arch.RowMajor,
    )


def samples(name):
    flag = tensor(tla.Int32)
    cube = (tensor(tla.Float16, (16, 16)), tensor(tla.Float16, (16, 16)), tensor(tla.Float32, (32, 16)))
    if name.startswith("wait-"):
        mixed = name.endswith("mixed")
        case = common.WaitCase("UInt64" if mixed else name.removeprefix("wait-"), mixed=mixed)
        args = (
            tensor(common.DTYPES[case.dtype]),
            flag,
            tensor(tla.UInt8),
            flag,
            tensor(tla.Int8),
            tensor(),
            *cube,
            tla.Int32(0),
            tla.Int32(1),
            tla.Int32(1),
            tla.Int32(0),
            tla.Int64(1),
            tla.Int32(-1),
            case,
        )
        return common.typed_wait, args
    if name.startswith("publication-"):
        return common.publication, (
            tensor(shape=(14 * 32 - 8,)),
            tensor(shape=(702 * 32 - 8,)),
            tensor(tla.Int32, (1, 48)),
            tensor(tla.Int32, (1, 48)),
            tensor(shape=(702 * 32 - 8,)),
            *cube,
            tla.Int32(1),
            tla.Int32(0),
            100,
            False,
            name.split("-")[1],
        )
    if name.startswith("network-"):
        engine = name.split("-")[1]
        transport = SyncTransport.UDMA if engine == "udma" else SyncTransport.MTE
        mixed = name.endswith("mixed")
        return network.network, (
            *(tensor(shape=(14 * 32 - 8,)) for _ in range(3)),
            *(tensor(shape=(8, 16)) for _ in range(3)),
            tensor(shape=(1, 16)),
            tensor(shape=(1, 16)),
            *cube,
            tla.Int32(1),
            network.NetworkCase("barrier", mixed, "put", transport, engine),
        )
    if name.startswith("protocol-"):
        ratio = 1 if name.endswith("1") else 2
        mixed = "mix-" in name
        case = network.ProtocolCase(
            mixed=mixed,
            icache=name == "protocol-icache",
            mixed_transports=name == "protocol-mixed-transports",
            ratio=ratio,
        )
        kernel = network.protocol_1_1 if mixed and ratio == 1 else network.protocol
        writers = 4 if mixed and ratio == 2 else 2
        return kernel, (
            tensor(tla.Int32, (1, (writers + 1) * 16)),
            tensor(tla.UInt8, (1, 3 * 2 * writers * 64)).mark_layout_dynamic(),
            tensor(tla.Int32, (1, 16)),
            *cube,
            tla.Int32(0),
            tla.Int32(2),
            tla.Int32(4 if mixed and ratio == 2 else 2),
            tla.Int32(3),
            tla.Int32(17),
            tla.Int64(0x123456789ABC),
            tla.Int32(29),
            case,
        )
    if name.startswith("bf16-"):
        return udma.bf16_quiet_observe, (
            *(tensor(tla.BFloat16) for _ in range(3)),
            tla.Int32(1),
            udma.RemoteCase(5, 13, name.split("-")[1], "s", dtype="BFloat16"),
        )
    if name in ("add-static", "add-dynamic"):
        return common.dynamic_ub_guard if name.endswith("dynamic") else common.ub_guard, (flag, flag, tla.Int32(1))
    if name.startswith("resource-"):
        kind = name.removeprefix("resource-")
        size = 188 * 1024 if kind in ("auto", "rdma", "set", "add") else 188 * 1024 + 32
        return common.resource_guard, (flag, flag, tla.Int32(1), kind, True, size)
    if name.startswith("cache-"):
        return common.cache_probe, (flag, int(name.split("-")[1]))
    if name == "set-multislot":
        return common.signal_case, (flag, *cube, tla.Int32(1), tla.Int32(3), False, True, True)
    raise ValueError(name)


@pytest.mark.parametrize(
    "name",
    [
        "wait-Int8",
        "wait-UInt64",
        "wait-Float32",
        "wait-mixed",
        "publication-mte",
        "publication-udma",
        "network-mte",
        "network-udma",
        "network-udma-mixed",
        "protocol-aiv",
        "protocol-mix-1",
        "protocol-mix-2",
        "protocol-icache",
        "protocol-mixed-transports",
        "bf16-get",
        "bf16-put",
        "add-static",
        "add-dynamic",
        "cache-0",
        "cache-1",
        "cache-2",
        "set-multislot",
        "resource-auto",
        "resource-rdma",
        "resource-set",
        "resource-mte",
        "resource-udma",
        "resource-wait",
    ],
)
def test_actual_fixture_kernel_links(tmp_path, name):
    if _execution._find_hivmc_a5() is None:
        pytest.skip("configure CANN to link the real E2E fixture")
    kernel, args = samples(name)
    artifact = tla_dist.compile(kernel, type_args=args, cache_dir=tmp_path)
    assert artifact.kernel_binary_path.is_file()
    assert artifact.artifacts.LLVM

    if name.startswith("cache-"):
        import json

        manifest = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())
        expected = "meta_op.mix_aiv.icache.c310.bc" if name == "cache-1" else "meta_op.mix_aiv.c310.bc"
        assert [Path(path).name for path in manifest["helper_bitcode_files"]] == [expected]
        mtime = artifact.kernel_binary_path.stat().st_mtime_ns
        _execution._MEMORY_COMPILE_CACHE.clear()
        for _ in range(2):
            hit = tla_dist.compile(kernel, type_args=args, cache_dir=tmp_path)
            assert hit.kernel_mode == "mix_aiv_1_0" and not hit.jit_module.print_config.mixed_core
            assert hit.kernel_binary_path.stat().st_mtime_ns == mtime
