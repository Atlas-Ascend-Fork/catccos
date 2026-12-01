# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(NOT CATLASS_BISHENG_ARCH STREQUAL "a5")
    return()
endif()

set(CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE 16 CACHE STRING "Consecutive ranks per UDMA domain")
if(NOT CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE MATCHES "^(1|2|4|8|16)$")
    message(FATAL_ERROR "GROUP_SIZE must be 1, 2, 4, 8, or 16 for this example")
endif()

# An empty backend builds the single-node UDMA path.
set(RDMA_DEFINITIONS)
if(CATCCOS_RDMA_BACKEND MATCHES "^(XSCALE|HNS_1825)$")
    list(APPEND RDMA_DEFINITIONS ACLSHMEMI_RDMA_K_BACKEND_${CATCCOS_RDMA_BACKEND}=1)
elseif(NOT CATCCOS_RDMA_BACKEND OR CATCCOS_RDMA_BACKEND STREQUAL "NONE")
    list(APPEND RDMA_DEFINITIONS CATCCOS_UDMA_ONLY=1)
else()
    message(FATAL_ERROR "Unsupported AllToAll MatMul RDMA backend: ${CATCCOS_RDMA_BACKEND}")
endif()
if(CATCCOS_RDMA_BACKEND STREQUAL "HNS_1825")
    if(NOT CATCCOS_HNS_1825_PI_ON_CHIP MATCHES "^[01]$")
        message(FATAL_ERROR "Set CATCCOS_HNS_1825_PI_ON_CHIP=0 or 1 to match the SHMEM SDK")
    endif()
    list(APPEND RDMA_DEFINITIONS ACLSHMEMI_HNS_1825_PI_ON_CHIP=${CATCCOS_HNS_1825_PI_ON_CHIP})
endif()

catccos_example_add_executable(
    a2a_matmul
    SOURCES main.cpp
    COMPILE_DEFINITIONS CATLASS_ARCH=3510 ${RDMA_DEFINITIONS}
        CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE=${CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE}
)
