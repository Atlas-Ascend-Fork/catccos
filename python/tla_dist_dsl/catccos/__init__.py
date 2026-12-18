# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CATCCOS Python namespace."""

from __future__ import annotations

import os
import sys

if os.getenv("ASCEND_HOME_PATH"):
    try:
        from . import _bc_compile
    except (ImportError, OSError) as exc:
        print(f"catccos: SHMEM bitcode prebuild skipped: {exc}", file=sys.stderr)
    else:
        _bc_compile.autobuild_on_import()

__all__ = ["tla_dist"]
