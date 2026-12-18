# 从源码构建 TLA Dist DSL

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [English](../../en/dsl/build.md)

从 CATCCOS 根目录开始，使用 Bash 和同一个 Linux Python 环境。先安装 SHMEM，再构建 AscendNPU-IR 和 CATCCOS DSL。最后一步会同时构建 CATLASS 的原生扩展。

## 1. 检查环境和源码

| 组件 | 要求 |
| --- | --- |
| 目标平台 | Ascend 950PR 或 950DT，提前加载 CANN 9.2.0 或更高版本的 `set_env.sh`。 |
| Python | 推荐 3.11。当前 CATLASS 支持 3.10–3.13，请选用有配套 SHMEM wheel 的 Python 版本。 |
| 编译工具 | CMake ≥ 3.28 且 < 4，Ninja ≥ 1.12，Clang 和 LLD ≥ 10。 |
| 上卡运行 | 在安装 SHMEM wheel 前准备与 Python、CANN 和设备配套的 PyTorch 和 `torch_npu`。 |

详细版本见 [CATLASS 环境准备](https://gitcode.com/cann/catlass/blob/3c6444de040dfbbf0c46a60b2aefd64dd4530ad6/python/tla_dsl/docs/zh/dsl_development/build_guide/environment.md)和 [SHMEM 快速入门](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/docs/quickstart.md)。请使用仓库记录的子模块版本。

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

若出现 `Missing`，先补齐工具。确保 `python`、`python3` 和 `python -m pip` 对应同一环境。

## 2. 安装 SHMEM 并检查通信后端

原生扩展默认使用 `3rdparty/shmem` 中的头文件。首次导入 `catccos` 时，DSL 优先使用 `cann-shmem` 提供的设备头文件编译 bitcode，运行时也从该包加载 SHMEM 动态库。安装 [项目指定的版本](../../../python/tla_dist_dsl/pyproject.toml)。若环境要求设置 `IBV_EXTEND_DRIVERS`，请在运行诊断和导入 `shmem` 或 `catccos` 前完成配置。

```bash
python -m pip install "cann-shmem==1.9.0.post20261214"
shmem-config --diagnose
```

检查 `native_load.ok` 为 `true`、`multi_so_conflict.detected` 为 `false`。在 Ascend 950 上，同一份 wheel 支持两种 RDMA 后端。需要 RDMA 时，在每台机器上核对 `backend.selected_backend`，XSCALE 应为 `950_xscale`，HNS_1825 应为 `950_hns1825`。

CATCCOS 在每个进程中读取一次 SHMEM 选定的后端，bitcode 编译和 MLIR 转换共用该选择。后端不可用时，显式 RDMA 操作会在 MLIR 转换时报错，MTE 和直连 UDMA 仍可用。更改配置后请重启 Python 进程。

当 SHMEM 在 sysfs 中未发现 RDMA 设备并默认选择 HNS_1825 时，CATCCOS 跳过固件检测，使用 `ACLSHMEMI_HNS_1825_PI_ON_CHIP=1` 进行离线编译。

其他 HNS_1825 环境下，CATCCOS 通过 `hinicadm5` 检查各卡的 NPU 固件和 hiroce5 驱动版本。两者都高于 `30.5.1.36` 时该卡使用片上 PI。只有所有卡均检测成功且均使用非片上 PI 时，`ACLSHMEMI_HNS_1825_PI_ON_CHIP` 才取 0。检测不完整或模式混用时会告警并取 1。该配置参与 bitcode 缓存匹配。

## 3. 构建 AscendNPU-IR

安装 CATLASS 构建依赖。

```bash
python -m pip install "pybind11==2.13.6" "setuptools-scm>=8"
```

首次构建时，先应用补丁，再编译并检查安装产物。以下命令使用 8 个并发任务，可根据可用内存设置 `IR_JOBS`。完整说明见 [CATLASS 的 AscendNPU-IR 构建指南](https://gitcode.com/cann/catlass/blob/3c6444de040dfbbf0c46a60b2aefd64dd4530ad6/python/tla_dsl/docs/zh/dsl_development/build_guide/ascend_npu_ir.md)。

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

如已构建同版本、带补丁的 IR，可跳过上面的补丁及编译步骤，直接将 `CATLASS_DSL_PREBUILT_ASCENDNPU_IR` 设为该 IR 源码根目录。若安装到其他位置，同时设置 `CATLASS_DSL_ASCENDNPU_IR_ROOT` 和 `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`。

## 4. 编译并安装 DSL

在 CATCCOS 根目录执行。需要指定缓存位置时，在启动 Python 前设置 `CATLASS_DSL_CACHE_DIR`。

```bash
(
  set -e
  cd python/tla_dist_dsl
  bash build.sh
  python -m pip install -e .
  python -c "from catccos import tla_dist; from catlass import tla"
)
```

`bash build.sh` 构建 CATLASS 类型桥接模块、CATCCOS 的 `_pipeline` 扩展和 `TlaDistCompile`，成功后打印 `CATCCOS TLA_DIST build complete`。

构建脚本将扩展、`bc_src` 和命令行工具链接到开发包中。源码环境缺少 SHMEM 设备头文件时，离线编译使用构建时链接的子模块头文件。这个链接不会打入 wheel。

`build.sh` 会把仓库锁定的 `3rdparty/catlass/python/tla_dsl` 以可编辑模式安装到当前 Python 环境。运行时按 Python 的标准导入顺序加载 `catlass`，无需先导入 `catccos`。请在同一环境中构建和运行，可用 `python -c "import catlass; print(catlass.__file__)"` 查看实际加载路径。

加载 CANN 环境后，首次导入 `catccos` 时，CATCCOS 使用 `$ASCEND_HOME_PATH/bin` 下的 `ccec` 和 `llvm-link` 编译两份 SHMEM bitcode。编译通信 kernel 时，AIV 使用 `shmem.aiv.c310.bc`，MIX 使用 `shmem.mix_aiv.c310.bc`。

两份文件保存在 CATLASS 的 bitcode 缓存下。设置 `CATLASS_DSL_CACHE_DIR` 后，路径为 `$CATLASS_DSL_CACHE_DIR/bc/catccos/<key>/`。使用同一缓存的多个 rank 只需编译一次。设备源码、受跟踪的头文件、类型表、RDMA 配置和工具链不变时，后续进程复用缓存。

从仓库根目录继续[生成 IR 并验证双卡精度](quickstart.md)。

### 验证合包

发布时，将 `catccos` 与同一子模块构建的 `catlass` 连同各自的原生扩展和编译资源打入同一个 wheel。因此，CATCCOS 的 `pyproject.toml` 不声明 `ascend-catlass` 依赖。单独从 `python/tla_dist_dsl` 构建的 wheel 只包含 `catccos`，需要另行安装匹配的 CATLASS。

验证合包时，在仓库外的空目录中放入合包 wheel 和 [wheel_smoke.py](../../../python/tla_dist_dsl/tests/wheel_smoke.py)。激活全新 Python 环境并加载 CANN 后，执行以下命令，检查两个模块是否来自同一个 wheel，并验证两种导入顺序、空缓存 BC 构建及 AIV、MIX 通信内核编译。

```bash
python -m pip install ./*.whl
python -I wheel_smoke.py
```

## 常见问题

| 现象或需求 | 处理方法 |
| --- | --- |
| `RDMA is not enabled for this module` | 按第 2 步检查运行时后端，调整配置后重启 Python。离线转换时指定目标后端。 |
| 导入成功但提示缺少 SHMEM bitcode | 导入时预编译失败仍可加载 Python 包，编译通信 kernel 需要对应的 bitcode。检查 CANN 环境和第 1 步的工具路径，修复后在新进程中执行 `python -c "import catccos"`。 |
| 修改源码后如何重新编译 | 修改设备函数后重启 Python。修改远端拷贝类型表后重新执行 `bash build.sh`。样例的 `--force-recompile` 只重编该 kernel。 |
| 清理并重新构建 DSL | 在 `python/tla_dist_dsl` 下执行 `bash build.sh --clean`，清理本地 DSL 构建和打包产物，重新构建 CATLASS DSL 和 CATCCOS DSL。 |
| 查看编译缓存或打印 IR | 在启动 Python 前设置 `CATLASS_DSL_CACHE`、`CATLASS_DSL_CACHE_DIR`、`CATLASS_DSL_FORCE_RECOMPILE` 或 `CATLASS_DSL_PRINT_IR`。 |
| 从顶层 CMake 启用 DSL | 配置 `-DCATCCOS_ENABLE_TLA_DIST_DSL=ON`，构建目标 `tla_dist-compiler`。 |
| 离线转换 MLIR | 运行 `TlaDistCompile input.mlir -o lowered.mlir`。使用 RDMA 时追加 `--rdma-backend=XSCALE` 或 `--rdma-backend=HNS_1825`。模块属性 `tla_dist.rdma_backend` 优先于命令行选项。Python 文件编译接口只调用包内的 `bin/TlaDistCompile`。 |

## 开发者测试

在 CATCCOS 根目录执行。以下命令使用默认构建目录。

```bash
cd python/tla_dist_dsl
python -m pip install -e ".[test]"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pytest -q
cmake --build csrc/mlir/build --target check-tla-dist-lit
```

缺少原生 MLIR 绑定时，部分 pytest 用例会跳过。设备端正确性另用[多卡端到端测试](../../../python/tla_dist_dsl/tests/end_to_end/README.md)验证。

复现门禁时，在仓库根目录准备 `pr_filelist.txt`，运行 `bash .gitcode/scripts/pre_smoke.sh`。用 `ut_type` 选择 `ir`、`lit` 或 `all`，用 `CI_DRY_RUN=1` 预览命令。脚本使用固定的 SHMEM 子模块，不构建 SHMEM。
