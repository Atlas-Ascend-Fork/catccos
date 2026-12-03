# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU header ODR and preprocessed export contracts; not Ascend compilation."""

from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess

import pytest

VECTOR = Path(__file__).resolve().parents[1] / "csrc/mlir/bc/Vector"
HELPERS = ("tlaDistCheckedState", "tlaDistCheckWorld", "tlaDistResources", "tlaDistCompleteLocal", "tlaDistLocalSync")


def test_inline_header_odr_and_unique_grouped_c_exports(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a host C++ compiler is needed for the CPU linkage contract")

    def run(*args):
        result = subprocess.run([str(arg) for arg in args], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    header = (VECTOR / "sync_common.h").read_text()
    assert not re.search(r"\bstatic\b|\bnamespace\s*\{", header)
    definitions = re.findall(r"CATLASS_DEVICE[^\n]*?\b(tlaDist\w+)\(", header)
    assert Counter(definitions) == Counter(HELPERS)
    (tmp_path / "sync_common.h").write_text(header)
    shutil.copyfile(VECTOR / "sync_policy.h", tmp_path / "sync_policy.h")
    # Replace only SDK types/attributes for the host ODR experiment. No device
    # algorithm is executed: the executable compares function addresses.
    (tmp_path / "dma_common.h").write_text(
        "#pragma once\n#define __aicore__\n#define __gm__\n"
        "#define __forceinline__ __inline__ __attribute__((always_inline))\n"
    )
    (tmp_path / "catlass/arch").mkdir(parents=True)
    macros = VECTOR.parents[5] / "3rdparty/catlass/include/catlass/detail/macros.hpp"
    assert "#define CATLASS_DEVICE __forceinline__ __aicore__" in macros.read_text()
    (tmp_path / "catlass/arch/arch.hpp").write_text(f'#include "{macros}"\n')
    (tmp_path / "shmem.h").write_text(
        "#pragma once\n#include <cstdint>\n"
        "struct Config { uint64_t aclshmem_ub; uint32_t ub_size, sync_id; };\n"
        "struct aclshmem_device_host_state_t { uint32_t version; int npes,mype; "
        "int topo_list[2]; void* p2p_device_heap_base[2]; Config mte_config,rdma_config; };\n"
        "inline aclshmem_device_host_state_t* aclshmemi_get_state() { return nullptr; }\n"
        "constexpr int ACLSHMEM_MAX_PES=2, ACLSHMEM_TRANSPORT_MTE=1, "
        "ACLSHMEM_TRANSPORT_ROCE=2, ACLSHMEM_TRANSPORT_UDMA=8, PIPE_ALL=0;\n"
        "inline void trap() {}\ninline void dcci_entire_cache() {}\n"
        "namespace AscendC { template<int> inline void PipeBarrier() {} "
        "template<bool> inline void SyncAll() {} }\n"
    )
    addresses = ",".join(f"reinterpret_cast<const void*>(&{name})" for name in HELPERS)
    units = []
    for name in ("first", "second"):
        unit = tmp_path / f"{name}.cpp"
        unit.write_text(
            '#include "sync_common.h"\n'
            f'extern "C" const void* {name}(int i) {{ const void* addresses[] = {{{addresses}}}; return addresses[i]; }}\n'
        )
        units.append(unit)
    main = tmp_path / "main.cpp"
    main.write_text(
        'extern "C" const void* first(int);\nextern "C" const void* second(int);\n'
        f"int main() {{ for(int i=0;i<{len(HELPERS)};++i) if(first(i)!=second(i)) return 1; return 0; }}\n"
    )
    binary = tmp_path / "odr"
    assert run(compiler, "-std=c++17", "-O0", "-D__CCE_AICORE_ENABLE_MIX__=1", *units, main, "-o", binary) == ""
    assert run(binary) == ""

    # Preprocess the actual registration macros, omitting SDK includes only.
    # This verifies source-level C exports and their ownership, not device ABI.
    exports = []
    for group in ("amo", "collective", "direct", "mem", "rma"):
        source = (VECTOR / f"{group}.cpp").read_text()
        source = re.sub(r"^\s*#include[^\n]*", "", source, flags=re.MULTILINE)
        unit = tmp_path / f"exports_{group}.cpp"
        unit.write_text(source)
        expanded = run(compiler, "-E", "-P", "-DCATLASS_ARCH=3510", "-DTLA_DIST_ENABLE_RDMA=1", unit)
        exports.extend(re.findall(r"\[aicore\]\s+__attribute__\(\([^)]*\)\)\s+\w+\s+(\w+)\s*\(", expanded))
    expected = {"shmem_ptr_addr", "shmem_udma_quiet", "_mlir_ciface_shmem_rdma_quiet", "tla_dist_signal_i32"}
    expected.update(
        f"tla_dist_{op}_all_{transport}" for op in ("sync", "barrier") for transport in ("auto", "mte", "rdma", "udma")
    )
    expected.update(f"tla_dist_wait_{dtype}" for dtype in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32"))
    for dtype in ("float", "bfloat16_t", "int32_t", "uint32_t"):
        for op in ("get", "put"):
            expected.add(f"_mlir_ciface_shmem_remote_{op}_gm_row_major_to_gm_row_major_{dtype}")
        expected.add(f"_mlir_ciface_shmem_remote_get_gm_row_major_to_ub_row_major_{dtype}")
        expected.add(f"_mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_{dtype}")
        expected.add(f"_mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_{dtype}_compact")
    for suffix in ("", "_bfloat16_t"):
        for op in ("get", "put"):
            expected.add(f"_mlir_ciface_shmem_rdma_{op}{suffix}")
            for pipe in ("s", "mte3"):
                expected.add(f"_mlir_ciface_shmem_udma_{pipe}_{op}{suffix}")
    assert len(expected) == 53
    assert Counter(exports) == Counter({name: 1 for name in expected})
