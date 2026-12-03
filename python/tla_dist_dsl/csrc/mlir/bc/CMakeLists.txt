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
        "${TLA_DIST_DSL_ROOT}/csrc/mlir/bc/Vector/sync_policy.h"
        "${TLA_DIST_DSL_ROOT}/csrc/mlir/bc/Vector/sync_common.h"
        "${TLA_DIST_DSL_ROOT}/catccos/tla_dist/_shmem_contract.json"
        "${TLA_DIST_DSL_SHMEM_ROOT}/include/host_device/shmem_common_types.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/shmemi_device_common.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/shmemi_device_common.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/shmem_device_so.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/shmemi_device_cc.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/shmem_device_mo.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/include/host/shmem_host_def.h"

        "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc/common.h"
        "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc/dma_common.h"
        "${CATCCOS_ROOT}/include/catccos/comm/tile/tile_remote_copy.hpp"
        "${CATCCOS_ROOT}/include/catccos/detail/remote_copy_type.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/engine/shmem_device_rdma.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/engine/shmem_device_udma.hpp"
        "${TLA_DIST_DSL_SHMEM_ROOT}/include/shmem.h"
        "${TLA_DIST_DSL_SHMEM_ROOT}/src/device/gm2gm/shmemi_device_cc.h"
      VERBATIM
    )
  endfunction()

  add_subdirectory(Vector)

  set(_tla_dist_bc_package_dir "${TLA_DIST_PYTHON_OUTPUT_DIR}/bc")
  set(_tla_dist_base_dir "${CMAKE_CURRENT_BINARY_DIR}/base")
  set(_tla_dist_base_outputs
    "${_tla_dist_base_dir}/meta_op.aic.c310.bc"
    "${_tla_dist_base_dir}/meta_op.aiv.c310.bc"
    "${_tla_dist_base_dir}/meta_op.aic.icache.c310.bc"
    "${_tla_dist_base_dir}/meta_op.aiv.icache.c310.bc")
  file(GLOB_RECURSE _tla_dist_base_sources CONFIGURE_DEPENDS
    "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc/*.cpp"
    "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/bc/*.h"
    "${TLA_DIST_CATLASS_INCLUDE_DIR}/*.hpp")
  add_custom_command(
    OUTPUT ${_tla_dist_base_outputs}
    COMMAND "${Python3_EXECUTABLE}"
            "${TLA_DIST_DSL_ROOT}/tools/build_base_bitcode.py"
            --catlass-dsl-root "${CATLASS_TLA_DSL_ROOT}"
            --ascend-home "${ASCEND_HOME_PATH}"
            --compiler-bin "${BISHENG_COMPILER_PATH}"
            --output-dir "${_tla_dist_base_dir}"
    DEPENDS
      "${TLA_DIST_DSL_ROOT}/tools/build_base_bitcode.py"
      "${CATLASS_TLA_DSL_ROOT}/catlass/bc_compile.py"
      "${TLA_DIST_BISHENG_TOOL}"
      ${_tla_dist_base_sources}
    VERBATIM)
  add_custom_target(tla_dist_base_bitcode DEPENDS ${_tla_dist_base_outputs})

  # HIVMC takes one template per core. Each AIV variant needs the SHMEM
  # implementation for its launch mode (pure AIV or the AIV half of MIX).
  function(tla_dist_link_aiv_templates kind shmem_bitcode)
    foreach(suffix "" ".icache")
      set(base "${_tla_dist_base_dir}/meta_op.aiv${suffix}.c310.bc")
      set(linked "${CMAKE_CURRENT_BINARY_DIR}/meta_op.tla_dist.${kind}${suffix}.c310.bc")
      set(packaged "${_tla_dist_bc_package_dir}/meta_op.${kind}${suffix}.c310.bc")
      add_custom_command(
        OUTPUT "${linked}" "${packaged}"
        COMMAND "${TLA_DIST_LLVM_LINK_TOOL}" "${base}" "${shmem_bitcode}" -o "${linked}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_tla_dist_bc_package_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${linked}" "${packaged}"
        DEPENDS tla_dist_base_bitcode tla_dist_shmem_vector_bitcode "${base}" "${shmem_bitcode}"
        VERBATIM)
      list(APPEND outputs "${linked}" "${packaged}")
    endforeach()
    add_custom_target(tla_dist_linked_${kind}_bitcode DEPENDS ${outputs})
  endfunction()

  tla_dist_link_aiv_templates(aiv "${TLA_DIST_AIV_BITCODE}")
  tla_dist_link_aiv_templates(mix_aiv "${TLA_DIST_MIX_AIV_BITCODE}")

  set(_tla_dist_copy_inputs
    "${_tla_dist_base_dir}/meta_op.aic.c310.bc"
    "${_tla_dist_base_dir}/meta_op.aic.icache.c310.bc"
    "${TLA_DIST_AIV_BITCODE}" "${TLA_DIST_MIX_AIV_BITCODE}")
  foreach(input IN LISTS _tla_dist_copy_inputs)
    get_filename_component(name "${input}" NAME)
    list(APPEND _tla_dist_copy_outputs "${_tla_dist_bc_package_dir}/${name}")
  endforeach()
  add_custom_command(
    OUTPUT ${_tla_dist_copy_outputs}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_tla_dist_bc_package_dir}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_tla_dist_copy_inputs} "${_tla_dist_bc_package_dir}"
    DEPENDS tla_dist_base_bitcode tla_dist_shmem_vector_bitcode ${_tla_dist_copy_inputs}
    VERBATIM)
  add_custom_target(tla_dist_shmem_bitcode DEPENDS ${_tla_dist_copy_outputs})
  add_dependencies(tla_dist_shmem_bitcode tla_dist_linked_aiv_bitcode tla_dist_linked_mix_aiv_bitcode)
endif()
