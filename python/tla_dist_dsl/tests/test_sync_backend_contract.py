# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Execute source-header ABI checks with CMake; no device support is inferred."""

import json
import shutil
import subprocess
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("corrupt", [False, True])
def test_header_abi_contract_rejects_changed_source(tmp_path, corrupt):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("CMake is unavailable")
    contract = json.loads((ROOT / "catccos/tla_dist/_shmem_contract.json").read_text())
    original = ROOT.parents[1] / "3rdparty/shmem"
    source = tmp_path / "shmem"
    for name in contract["headers"]:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / name, target)
    if corrupt:
        changed = source / next(iter(contract["headers"]))
        changed.write_bytes(changed.read_bytes() + b"\n// incompatible state layout\n")
    result = subprocess.run(
        [
            cmake,
            f"-DTLA_DIST_DSL_ROOT={ROOT}",
            f"-DTLA_DIST_DSL_SHMEM_ROOT={source}",
            "-P",
            str(ROOT / "csrc/mlir/cmake/SyncBackendContract.cmake"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode != 0) == corrupt, result.stdout + result.stderr
    if corrupt:
        assert "does not match" in result.stderr
