# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

function(tla_dist_link_vector_modules core_type output)
  set(modules)
  foreach(module IN ITEMS amo collective direct mem rma)
    set(bitcode "${CMAKE_CURRENT_BINARY_DIR}/${module}.${core_type}.c310.bc")
    tla_dist_compile_vector_bitcode(
      "${CMAKE_CURRENT_SOURCE_DIR}/${module}.cpp" "${core_type}" "${bitcode}")
    list(APPEND modules "${bitcode}")
  endforeach()
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${TLA_DIST_LLVM_LINK_TOOL}" ${modules} -o "${output}"
    DEPENDS ${modules}
    VERBATIM)
endfunction()

set(TLA_DIST_AIV_BITCODE "${CMAKE_CURRENT_BINARY_DIR}/shmem.aiv.c310.bc")
set(TLA_DIST_MIX_AIV_BITCODE "${CMAKE_CURRENT_BINARY_DIR}/shmem.mix_aiv.c310.bc")
tla_dist_link_vector_modules(aiv "${TLA_DIST_AIV_BITCODE}")
tla_dist_link_vector_modules(mix_aiv "${TLA_DIST_MIX_AIV_BITCODE}")

# A custom command's OUTPUT must be consumed by a target in the same CMake
# directory. Keep the raw bitcode rules reachable from the generated Ninja
# graph before the parent directory packages their files.
add_custom_target(tla_dist_shmem_vector_bitcode
  DEPENDS "${TLA_DIST_AIV_BITCODE}" "${TLA_DIST_MIX_AIV_BITCODE}")

set(TLA_DIST_AIV_BITCODE "${TLA_DIST_AIV_BITCODE}" PARENT_SCOPE)
set(TLA_DIST_MIX_AIV_BITCODE "${TLA_DIST_MIX_AIV_BITCODE}" PARENT_SCOPE)
