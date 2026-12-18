# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tag the CATCCOS wheel for its native Python extension and host platform."""

import sysconfig
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.tags import sys_tags


class NativeWheelTag(BuildHookInterface):
    def initialize(self, version, build_data):
        package = Path(self.root) / "catccos/tla_dist"
        pipeline = f"_pipeline{sysconfig.get_config_var('EXT_SUFFIX')}"
        # Only package CATCCOS inputs. The source-only shmem link points to a full checkout.
        for name in (pipeline, "bin/TlaDistCompile", "bc_src/Vector", "bc_src/include", "bc_src/RemoteCopyTypes.inc"):
            source = package / name
            if not source.exists():
                raise RuntimeError(f"Missing {name}. Run build.sh with the wheel's Python interpreter.")
            if version != "editable":
                build_data["force_include"][str(source.resolve())] = f"catccos/tla_dist/{name}"
        tag = next(sys_tags())
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        build_data["pure_python"] = False
        build_data["tag"] = f"{tag.interpreter}-{tag.abi}-{platform}"
