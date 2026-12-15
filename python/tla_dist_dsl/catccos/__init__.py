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
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from types import ModuleType


class _PinnedCatlassFinder(MetaPathFinder):
    """Resolve only Catlass from the pinned tree, leaving other imports alone."""

    def __init__(self, source_root: Path) -> None:
        self.source_root = source_root

    def find_spec(self, fullname: str, path: object = None, target: ModuleType | None = None) -> ModuleSpec | None:
        if fullname != "catlass":
            return None
        return PathFinder.find_spec(fullname, [str(self.source_root)])


def _bootstrap_source_tree() -> None:
    """Prefer the pinned Catlass source tree without changing its bridge."""
    tla_dist_root = Path(__file__).resolve().parents[1]
    catccos_root = tla_dist_root.parents[1]
    pinned_tla = catccos_root / "3rdparty" / "catlass" / "python" / "tla_dsl"
    if (pinned_tla / "catlass" / "__init__.py").is_file():
        finder = _PinnedCatlassFinder(pinned_tla)
        try:
            path_finder_index = sys.meta_path.index(PathFinder)
        except ValueError:
            sys.meta_path.append(finder)
        else:
            # Keep existing loaders ahead of the filesystem package lookup.
            sys.meta_path.insert(path_finder_index, finder)


_bootstrap_source_tree()

if os.getenv("ASCEND_HOME_PATH"):
    try:
        from . import _bc_compile
    except (ImportError, OSError) as exc:
        print(f"catccos: SHMEM bitcode prebuild skipped: {exc}", file=sys.stderr)
    else:
        _bc_compile.autobuild_on_import()

__all__ = ["tla_dist"]
