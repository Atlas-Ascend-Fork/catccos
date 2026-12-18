#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

clean_arg=""
while (( $# )); do
  case "$1" in
    --clean) clean_arg="--clean" ;;
    -h|--help)
      echo "Usage: bash build.sh [--clean]"
      echo "  --clean    Clean DSL build artifacts and rebuild CATLASS and CATCCOS."
      echo "CATCCOS uses the RDMA backend selected by cann-shmem at runtime."
      exit 0
      ;;
    *) echo "error: unknown argument: $1" >&2; exit 1 ;;
  esac
  shift
done

tla_dist_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
catccos_root="$(cd "${tla_dist_root}/../.." && pwd)"
export CATLASS_TLA_DSL_ROOT="${catccos_root}/3rdparty/catlass/python/tla_dsl"
catlass_tla_root="${CATLASS_TLA_DSL_ROOT}"
shmem_root="${TLA_DIST_DSL_SHMEM_ROOT:-${catccos_root}/3rdparty/shmem}"
build_dir="${TLA_DIST_DSL_BUILD_DIR:-${tla_dist_root}/csrc/mlir/build}"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  echo "error: ASCEND_HOME_PATH is not set" >&2
  exit 1
fi
if [[ ! -f "${catlass_tla_root}/csrc/mlir/CMakeLists.txt" ]]; then
  echo "error: Catlass Python TLA DSL not found at ${catlass_tla_root}" >&2
  echo "initialize the pinned submodule from ${catccos_root}:" >&2
  echo "  git submodule update --init 3rdparty/catlass" >&2
  exit 1
fi
if [[ ! -f "${catlass_tla_root}/build.sh" ]]; then
  echo "error: Catlass Python TLA DSL build script not found at ${catlass_tla_root}/build.sh" >&2
  exit 1
fi
if [[ ! -f "${shmem_root}/include/shmem.h" ]]; then
  echo "error: ACLSHMEM source tree not found at ${shmem_root}" >&2
  exit 1
fi

# Build the CATLASS bridge, the communication extension and CLI.
if [[ -z "${CATLASS_DSL_PREBUILT_ASCENDNPU_IR:-}" &&
      -n "${TLA_DSL_PREBUILT_ASCENDNPU_IR:-}" ]]; then
  export CATLASS_DSL_PREBUILT_ASCENDNPU_IR="${TLA_DSL_PREBUILT_ASCENDNPU_IR}"
fi
# Use the active Python package's headers, rather than a different pybind11
# installed under the Conda prefix and found first by CMake.
pybind11_cmake_dir="$(python -m pybind11 --cmakedir)"
pybind11_cmake_arg="$(python -c 'import shlex, sys; print(shlex.quote("-Dpybind11_DIR=" + sys.argv[1]))' "${pybind11_cmake_dir}")"
# Catlass reads these explicit source/install settings. Keep both builds
# on the same AscendNPU-IR tree when the shared-root override is provided.
export CATLASS_DSL_ASCENDNPU_IR_ROOT="${CATLASS_DSL_ASCENDNPU_IR_ROOT:-${CATLASS_DSL_PREBUILT_ASCENDNPU_IR:-${catlass_tla_root}/3rdparty/AscendNPU-IR}}"
export CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR="${CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR:-${CATLASS_DSL_ASCENDNPU_IR_ROOT}/build/install}"
if [[ -n "${clean_arg}" ]]; then
  # An override may point at a shared directory or the source tree itself.
  if [[ -d "${build_dir}" ]]; then
    if [[ "${build_dir}" != "${tla_dist_root}/csrc/mlir/build" && -n "$(ls -A -- "${build_dir}")" ]] &&
       { [[ -f "${build_dir}/CMakeLists.txt" ]] ||
         ! grep -Fxsq "CMAKE_HOME_DIRECTORY:INTERNAL=${tla_dist_root}/csrc/mlir" "${build_dir}/CMakeCache.txt"; }; then
      echo "error: refusing to clean ${build_dir}: not a CATCCOS DSL build directory" >&2
      exit 1
    fi
    rm -rf -- "${build_dir}"
  fi
  echo "==> Cleaning CATCCOS DSL build artifacts"
  rm -rf -- "${tla_dist_root}/build" "${tla_dist_root}/dist" \
    "${tla_dist_root}"/*.egg-info "${tla_dist_root}/.pytest_cache"
fi
echo "==> Building pinned Catlass native type bridge"
CMAKE_ARGS="${CMAKE_ARGS:-} ${pybind11_cmake_arg}" \
PIP_NO_BUILD_ISOLATION="${PIP_NO_BUILD_ISOLATION:-false}" \
  bash "${catlass_tla_root}/build.sh" ${clean_arg:+"${clean_arg}"}
if ! compgen -G "${catlass_tla_root}/catlass/_tla_type_bridge_native*.so" >/dev/null &&
   ! compgen -G "${catlass_tla_root}/csrc/mlir/build/python/catlass/_tla_type_bridge_native*.so" >/dev/null; then
  echo "error: Catlass build completed without producing _tla_type_bridge_native*.so" >&2
  exit 1
fi

cmake_args=(
  -G Ninja
  -S "${tla_dist_root}/csrc/mlir"
  -B "${build_dir}"
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
  -DCMAKE_C_COMPILER="${CC:-$(command -v clang)}"
  -DCMAKE_CXX_COMPILER="${CXX:-$(command -v clang++)}"
  -DCMAKE_SYSROOT=/
  -Dpybind11_DIR="${pybind11_cmake_dir}"
  -DCATLASS_TLA_DSL_ROOT="${catlass_tla_root}"
  -DTLA_DIST_DSL_SHMEM_ROOT="${shmem_root}"
)
if [[ -n "${CATLASS_DSL_PREBUILT_ASCENDNPU_IR:-}" ]]; then
  cmake_args+=(-DCATLASS_DSL_PREBUILT_ASCENDNPU_IR="${CATLASS_DSL_PREBUILT_ASCENDNPU_IR}")
fi
if [[ -n "${MLIR_TBLGEN_INCLUDE_DIR:-}" ]]; then
  cmake_args+=(-DMLIR_TBLGEN_INCLUDE_DIR="${MLIR_TBLGEN_INCLUDE_DIR}")
fi

cmake "${cmake_args[@]}"
cmake --build "${build_dir}" --target tla_dist-compiler

# Editable imports and wheel packaging use the same artifacts, even for a custom build directory.
# create symlinks to the build artifacts in the package directory so that developer can use the
# same import path as the installed package.
native_dir="$(cd "${build_dir}/python/catccos/tla_dist" && pwd)"
package_dir="${tla_dist_root}/catccos/tla_dist"
pipeline="_pipeline$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
mkdir -p "${package_dir}/bin"
for artifact in "${pipeline}" bc_src bin/TlaDistCompile; do
  if [[ ! -e "${native_dir}/${artifact}" ]]; then
    echo "error: missing build artifact: ${native_dir}/${artifact}" >&2
    exit 1
  fi
  if [[ -e "${package_dir}/${artifact}" && ! -L "${package_dir}/${artifact}" ]]; then
    echo "error: refusing to replace ${package_dir}/${artifact}" >&2
    exit 1
  fi
  ln -sfnT "${native_dir}/${artifact}" "${package_dir}/${artifact}"
done

echo "CATCCOS TLA_DIST build complete: ${build_dir}"
echo "Built the CATLASS bridge, CATCCOS _pipeline extension and TlaDistCompile."
echo "Install the CATCCOS Python package:"
echo "  python -m pip install -e ${tla_dist_root}"
