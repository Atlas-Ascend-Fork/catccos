# Build TLA Dist DSL from source

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [简体中文](../../zh/dsl/build.md)

Start at the CATCCOS root in Bash and use one Python environment on Linux. Install SHMEM, then build AscendNPU-IR and the CATCCOS DSL. The last step also builds the CATLASS native extension.

## 1. Check the environment and sources

| Component | Requirement |
| --- | --- |
| Target | Ascend 950PR or 950DT. Source `set_env.sh` from CANN 9.2.0 or later first. |
| Python | Use 3.11 for this walkthrough. CATLASS supports 3.10–3.13. Choose a Python version with a compatible SHMEM wheel. |
| Tools | CMake ≥ 3.28 and < 4, Ninja ≥ 1.12, Clang and LLD ≥ 10. |
| Device execution | Install PyTorch and `torch_npu` compatible with Python, CANN and the device before installing the SHMEM wheel. |

See the [CATLASS prerequisites](https://gitcode.com/cann/catlass/blob/3c6444de040dfbbf0c46a60b2aefd64dd4530ad6/python/tla_dsl/docs/en/dsl_development/build_guide/environment.md) and [SHMEM quick start](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/docs/quickstart_en.md). Use the submodule revisions recorded by CATCCOS.

```bash
python --version
echo "${ASCEND_HOME_PATH:?source the CANN environment first}"
for tool in python python3 clang clang++ ld.lld cmake ninja bisheng; do
  command -v "$tool" || echo "Missing $tool"
done
for tool in ccec llvm-link; do
  test -x "$ASCEND_HOME_PATH/bin/$tool" || echo "Missing $ASCEND_HOME_PATH/bin/$tool"
done
git submodule update --init 3rdparty/catlass 3rdparty/shmem
git -C 3rdparty/catlass submodule update --init --recursive python/tla_dsl/3rdparty/AscendNPU-IR
```

Resolve any `Missing` entries first. Check that `python`, `python3` and `python -m pip` use the same environment.

## 2. Install SHMEM and check the communication backend

The native extension uses headers from `3rdparty/shmem` by default. On the first import of `catccos`, the DSL prefers the device headers from `cann-shmem` for bitcode compilation. The same package supplies the SHMEM runtime libraries. Install the [pinned version](../../../python/tla_dist_dsl/pyproject.toml). If your environment requires `IBV_EXTEND_DRIVERS`, set it before running diagnostics or importing `shmem` or `catccos`.

```bash
python -m pip install "cann-shmem==1.9.0.post20261214"
shmem-config --diagnose
```

Check that `native_load.ok` is `true` and `multi_so_conflict.detected` is `false`. One wheel supports both RDMA backends on Ascend 950. For RDMA, check `backend.selected_backend` on each node. Expect `950_xscale` for XSCALE or `950_hns1825` for HNS_1825.

CATCCOS reads the backend selected by SHMEM once per process and uses it for both bitcode compilation and MLIR lowering. If the backend is unavailable, explicit RDMA operations fail during lowering. MTE and direct UDMA remain available. Restart Python after changing the configuration.

When SHMEM finds no RDMA devices in sysfs and defaults to HNS_1825, CATCCOS skips the firmware check and uses `ACLSHMEMI_HNS_1825_PI_ON_CHIP=1` for offline compilation.

For other HNS_1825 configurations, CATCCOS uses `hinicadm5` to check each card's NPU firmware and hiroce5 driver. A card uses on-chip PI when both versions exceed `30.5.1.36`. CATCCOS sets `ACLSHMEMI_HNS_1825_PI_ON_CHIP` to 0 only when detection succeeds on all cards and none uses on-chip PI. Mixed modes or incomplete detection trigger a warning and select 1. This setting contributes to the bitcode cache key.

## 3. Build AscendNPU-IR

Install the CATLASS build dependencies.

```bash
python -m pip install "pybind11==2.13.6" "setuptools-scm>=8"
```

For the first build, apply the patches before compiling and checking the installation. Set `IR_JOBS` according to the available memory. The example uses eight parallel jobs. See the [CATLASS AscendNPU-IR guide](https://gitcode.com/cann/catlass/blob/3c6444de040dfbbf0c46a60b2aefd64dd4530ad6/python/tla_dsl/docs/en/dsl_development/build_guide/ascend_npu_ir.md) for details.

```bash
export CATLASS_DSL_ASCENDNPU_IR_ROOT="$PWD/3rdparty/catlass/python/tla_dsl/3rdparty/AscendNPU-IR"
(
  set -e
  cc_path="$(command -v clang)"
  cxx_path="$(command -v clang++)"
  bash 3rdparty/catlass/python/tla_dsl/tools/patches/apply_patch.sh
  cd "$CATLASS_DSL_ASCENDNPU_IR_ROOT"
  ./build-tools/build.sh --c-compiler "$cc_path" --cxx-compiler "$cxx_path" \
    --add-cmake-options=-DCMAKE_SYSROOT=/ --add-cmake-options=-DLLVM_ENABLE_ZSTD=OFF \
    --add-cmake-options=-DLLVM_ENABLE_RTTI=ON --build-type Release -j "${IR_JOBS:-8}" \
    --enable-assertion --disable-werror --disable-mlir-werror --disable-bishengir-werror \
    --build-triton --enable-lld --bishengir-publish OFF --build ./build
  test -f build/install/lib/cmake/mlir/MLIRConfig.cmake
)
```

If you already have a matching patched IR build, skip the patch and build commands and set `CATLASS_DSL_PREBUILT_ASCENDNPU_IR` to its source root. For a separate install location, set both `CATLASS_DSL_ASCENDNPU_IR_ROOT` and `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`.

## 4. Build and install the DSL

Run from the CATCCOS root. To choose a cache directory, set `CATLASS_DSL_CACHE_DIR` before starting Python.

```bash
(
  set -e
  cd python/tla_dist_dsl
  bash build.sh
  python -m pip install -e .
  python -c "from catccos import tla_dist; from catlass import tla"
)
```

`bash build.sh` builds the CATLASS type bridge, the CATCCOS `_pipeline` extension and `TlaDistCompile`. It prints `CATCCOS TLA_DIST build complete` on success.

The build script links the extension, `bc_src` and CLI into the editable package. When the installed SHMEM device headers are unavailable, offline source builds use the headers linked from the SHMEM submodule. The wheel excludes that link.

`build.sh` installs the pinned `3rdparty/catlass/python/tla_dsl` submodule in editable mode in the active Python environment. At runtime, Python resolves `catlass` normally in either import order. Build and run in the same environment. To check the loaded path, run `python -c "import catlass; print(catlass.__file__)"`.

On the first import of `catccos` with CANN active, CATCCOS uses `ccec` and `llvm-link` from `$ASCEND_HOME_PATH/bin` to build two SHMEM bitcode files. The compiler links `shmem.aiv.c310.bc` for AIV communication kernels and `shmem.mix_aiv.c310.bc` for MIX kernels.

CATCCOS stores both files in the CATLASS bitcode cache. If you set `CATLASS_DSL_CACHE_DIR`, the path is `$CATLASS_DSL_CACHE_DIR/bc/catccos/<key>/`. Ranks sharing the cache build the files once. Later processes reuse them while the device sources, tracked headers, type table, RDMA settings and toolchain stay the same.

From the repository root, [generate IR and verify two-device results](quickstart.md).

### Verify the combined wheel

The release wheel bundles `catccos` with `catlass` built from the same pinned submodule, including native extensions and compilation resources for both. The CATCCOS `pyproject.toml` therefore omits the `ascend-catlass` dependency. A wheel built from `python/tla_dist_dsl` alone contains only `catccos` and requires a matching CATLASS installation.

To verify the release, put only the combined wheel and [wheel_smoke.py](../../../python/tla_dist_dsl/tests/wheel_smoke.py) in an empty directory outside the checkout. Activate a fresh Python environment, load CANN and run the commands below in that directory. The test checks that both modules come from the same wheel and verifies both import orders, cold-cache bitcode builds and compilation of AIV and MIX communication kernels.

```bash
python -m pip install ./*.whl
python -I wheel_smoke.py
```

## Troubleshooting and options

| Symptom or task | Action |
| --- | --- |
| `RDMA is not enabled for this module` | Check the runtime backend in step 2 and restart Python after adjusting the configuration. For offline lowering, specify the target backend. |
| Import succeeds but SHMEM bitcode is missing | Python can import the package after a prebuild failure. Communication kernels need the matching bitcode. Check the CANN environment and tool paths in step 1, then run `python -c "import catccos"` in a fresh process. |
| Recompile after source changes | Restart Python after editing device helpers. Rerun `bash build.sh` after changing the remote-copy type table. The example's `--force-recompile` flag only rebuilds that kernel. |
| Clean and rebuild the DSL | In `python/tla_dist_dsl`, run `bash build.sh --clean` to remove local DSL build and packaging artifacts and rebuild both CATLASS DSL and CATCCOS DSL. |
| Configure the compiler cache or print IR | Set `CATLASS_DSL_CACHE`, `CATLASS_DSL_CACHE_DIR`, `CATLASS_DSL_FORCE_RECOMPILE` or `CATLASS_DSL_PRINT_IR` before starting Python. |
| Build through the top-level CMake project | Configure `-DCATCCOS_ENABLE_TLA_DIST_DSL=ON` and build `tla_dist-compiler`. |
| Lower MLIR offline | Run `TlaDistCompile input.mlir -o lowered.mlir`. For RDMA, add `--rdma-backend=XSCALE` or `--rdma-backend=HNS_1825`. The module attribute `tla_dist.rdma_backend` takes precedence over the CLI option. The Python file compiler only uses the bundled `bin/TlaDistCompile`. |

## Developer tests

Run from the CATCCOS root with the default build directory.

```bash
cd python/tla_dist_dsl
python -m pip install -e ".[test]"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pytest -q
cmake --build csrc/mlir/build --target check-tla-dist-lit
```

Some pytest cases are skipped if native MLIR bindings are missing. Verify device correctness independently with the [multi-device suite](../../../python/tla_dist_dsl/tests/end_to_end/README.md).

To reproduce the CI checks, prepare `pr_filelist.txt` at the repository root and run `bash .gitcode/scripts/pre_smoke.sh`. Set `ut_type` to `ir`, `lit` or `all`. Use `CI_DRY_RUN=1` to preview commands. The script uses the pinned SHMEM submodule without building SHMEM.
