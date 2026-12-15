# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(BISHENGIR_BUILD_TEMPLATE)
  if(NOT BISHENG_COMPILER_PATH)
    set(BISHENG_COMPILER_PATH "${ASCEND_HOME_PATH}/bin")
  endif()
  set(TLA_DIST_BISHENG_TOOL "${BISHENG_COMPILER_PATH}/ccec")
  set(TLA_DIST_LLVM_LINK_TOOL "${BISHENG_COMPILER_PATH}/llvm-link")
  if(NOT EXISTS "${TLA_DIST_BISHENG_TOOL}" OR
     NOT EXISTS "${TLA_DIST_LLVM_LINK_TOOL}")
    message(FATAL_ERROR
      "Cannot find ccec or llvm-link under ${BISHENG_COMPILER_PATH}")
  endif()

  function(tla_dist_compile_vector_bitcode source core_type output)
    set(bisheng_args
      -O2
      -x cce
      --cce-auto-sync=off
      --cce-aicore-only
      --cce-generic-addrspace=off
      "${source}"
      -emit-llvm
      -c
      -mllvm -disable-llvm-optzns
      -DCATLASS_ARCH=3510
      -DTLA_DIST_ENABLE_RDMA=${TLA_DIST_ENABLE_RDMA}
      ${TLA_DIST_RDMA_COMPILE_OPTIONS}
      -DTILING_KEY_VAR
      -DL2_CACHE_HINT
      -Wno-ignored-attributes
      "-I${TLA_DIST_RMA_TYPES_DIR}"
      "-I${ASCEND_HOME_PATH}/include"
      "-I${ASCEND_HOME_PATH}/compiler/tikcpp"
      "-I${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
      "-I${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
      "-I${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
      "-I${TLA_DIST_CATLASS_INCLUDE_DIR}"
      "-I${CATCCOS_ROOT}/include"
      "-I${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc"
      "-I${TLA_DIST_DSL_SHMEM_ROOT}/include"
      "-I${TLA_DIST_DSL_SHMEM_ROOT}/src"
      "-I${TLA_DIST_DSL_SHMEM_ROOT}/src/device"
      "-I${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt"
      --cce-enable-print
    )
    if(core_type STREQUAL "mix_aiv")
      # These are plain C ABI helper definitions, not a mixed kernel entry.
      # Select the MIX header implementations (including SyncAll<true>), but
      # leave MIX splitting/codegen to the final HIVMC invocation. Enabling
      # ccec MIX codegen here can make the unsuffixed helper exports unavailable
      # to the calls emitted by TlaDistLowerCommPass.
      list(APPEND bisheng_args -D__CCE_AICORE_ENABLE_MIX__=1
           -DTLA_DIST_REQUIRE_MIX_SYNC)
    elseif(NOT core_type STREQUAL "aiv")
      message(FATAL_ERROR "Unsupported TLA_DIST device core type: ${core_type}")
    endif()
    list(APPEND bisheng_args --cce-aicore-arch=dav-c310-vec -std=c++17 -o "${output}")

    add_custom_command(
      OUTPUT "${output}"
      COMMAND "${TLA_DIST_BISHENG_TOOL}" ${bisheng_args}
      COMMAND_EXPAND_LISTS
      DEPENDS
        "${source}"
        "${TLA_DIST_RMA_TYPES_DIR}/RemoteCopyTypes.inc"
        "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc/common.h"
        "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc/dma_common.h"
        "${CATCCOS_ROOT}/include/catccos/comm/tile/tile_remote_copy.hpp"
        "${CATCCOS_ROOT}/include/catccos/detail/remote_copy_type.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/engine/shmem_device_rdma.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/engine/shmem_device_udma.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/include/shmem.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/shmemi_device_cc.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/shmemi_device_simt_common_impl.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/team/shmemi_device_simt_team.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/gm2gm/shmemi_device_simt_rma.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/ub2gm/shmemi_device_simt_rma.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/gm2gm/engine/shmemi_device_simt_mte.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/ub2gm/mte/shmemi_device_simt_mte.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device_simt/gm2gm/engine/shmemi_device_simt_udma.h"
      VERBATIM
    )
  endfunction()

  add_subdirectory(Vector)

  set(_tla_dist_bc_package_dir "${TLA_DIST_PYTHON_OUTPUT_DIR}/bc")
  set(_tla_dist_copy_inputs "${TLA_DIST_AIV_BITCODE}" "${TLA_DIST_MIX_AIV_BITCODE}")
  foreach(input IN LISTS _tla_dist_copy_inputs)
    get_filename_component(name "${input}" NAME)
    list(APPEND _tla_dist_copy_outputs "${_tla_dist_bc_package_dir}/${name}")
  endforeach()
  add_custom_command(
    OUTPUT ${_tla_dist_copy_outputs}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_tla_dist_bc_package_dir}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_tla_dist_copy_inputs} "${_tla_dist_bc_package_dir}"
    DEPENDS tla_dist_shmem_vector_bitcode ${_tla_dist_copy_inputs}
    VERBATIM)
  add_custom_target(tla_dist_shmem_bitcode DEPENDS ${_tla_dist_copy_outputs})
endif()
