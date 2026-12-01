# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile and execute the shared route/resource policy with a Host C++ compiler."""

import shutil
import subprocess
from pathlib import Path
import pytest


def test_pinned_route_and_add_policy(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("Host C++ compiler is unavailable")
    header = Path(__file__).resolve().parents[1] / "csrc/mlir/bc/Vector/sync_policy.h"
    source = tmp_path / "policy.cpp"
    source.write_text(
        '#include "'
        + str(header)
        + '"\n'
        + r"""
#include <cassert>
using namespace tla_dist_sync;
int main() {
    for(bool roce:{false,true}) for(bool sdma:{false,true}) {
        assert(peerRouteAllowed(true,true,roce,sdma,false));
        assert(peerRouteAllowed(true,true,roce,sdma,true)==(!roce&&!sdma));
        assert(!peerRouteAllowed(false,true,roce,sdma,false));
        assert(!peerRouteAllowed(true,false,roce,sdma,false));
    }
    assert(addResourcesAllowed(192*1024,16*1024,0));
    assert(!addResourcesAllowed(0,16*1024,0));
    assert(!addResourcesAllowed(192*1024,16*1024,1));
    assert(!addResourcesAllowed(192*1024,32,0));
}
"""
    )
    # initializer-list loops above are intentional, not device-side emulation.
    source.write_text('#include <initializer_list>\n' + source.read_text())
    binary = tmp_path / "policy"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)
