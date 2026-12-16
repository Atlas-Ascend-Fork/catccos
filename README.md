# CATCCOS

[English](README_en.md)

CATCCOS（**CA**NN **T**emplates for **C**ompute-**C**ommunication **O**verlap **S**ubroutines）是昇腾计算-通信融合算子模板库。开发者可以用 C++ 模板或 Python DSL 将矩阵计算和跨卡通信编排到同一个 kernel 中，让不同数据块的计算与通信并行执行。

[文档索引](docs/README.md) · [C++ 快速上手](docs/zh/quickstart.md) · [Python DSL 快速上手](docs/zh/dsl/quickstart.md) · [DSL 样例](python/tla_dist_dsl/README.md)

## 🧩 模板分层设计

![api_level](docs/zh/images/api_level.drawio.svg)

[分层 API](docs/zh/api/api.md) · [算子总览](docs/zh/operators.md) · [通信调度](docs/zh/comm_swizzle/comm_swizzle_algorithm.md)

## 📁 目录结构说明

```text
catccos
├── 3rdparty    # CATLASS、SHMEM 等依赖
├── docs        # 文档（索引见 docs/README.md，算子见 docs/zh/operators.md）
├── examples    # kernel使用样例
├── include     # 模板头文件
├── pre-commit  # CI 代码检查与自动格式化的配置文件
├── python      # TLA Dist DSL、通算融合样例和测试
├── tests       # 单元测试与动态 tiling 测试
├── tools       # AscendTimer 打点计时工具
└── utils       # 算子注册、日志、共享内存等通用辅助代码
```

## 💻 C++ 样例的软硬件要求

Python DSL 的工具链和硬件要求见[源码构建指南](docs/zh/dsl/build.md)。

- 硬件平台:
  - **CPU**: `aarch64`/`x86_64`
  - **NPU**: Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品
  - 各算子的具体硬件支持范围以[算子总览](docs/zh/operators.md)中的“硬件平台”列为准。

  安装 CANN 时，请参考 [CANN 快速安装](https://www.hiascend.com/cann/download?versionId=794&ids=d803%2Ch0501%2Ch0601%2Ch0703&currentTab=1)，按版本、产品系列、CPU 架构和操作系统下载对应软件包，并执行页面提供的安装命令。不确定产品系列时，点击页面中的“我不知道硬件信息”按提示确认。

- 软件版本:
  - `gcc >= 7.5, < 13`（已测试`7.5`，`8.3`，`9.3`，`11.4`，建议使用9.3以上版本。）
  - 使用默认的 Unix Makefiles 生成器构建样例时，要求 `CMake >= 3.20`（内核编译规则使用 `DEPFILE`）。
  - `python >= 3.10, < 3.13`（当前 `requirements.txt` 约束的 NumPy 和 SciPy 版本不支持 Python 3.13。）

- CANN版本:

| CANN包类别 | 版本要求                    | 获取方式                                                                                                             |
| ---------- | --------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 社区版     | 8.5.0.alpha002 及之后版本 | [社区CANN包下载地址](https://www.hiascend.com/developer/download/community/result?cann=8.5.0.alpha002) |
| 商用版     | 8.5.0及之后版本           | 请咨询对应Support/SupportE获取                                                                                       |

- 安装CANN开发套件包:
```bash
chmod +x Ascend-cann-toolkit_<version>_linux-<arch>.run
./Ascend-cann-toolkit_<version>_linux-<arch>.run --install
```

若通过 conda 渠道安装 CANN，工具链目录布局可能与 `.run` 安装不同：`bisheng` 可能位于
`$ASCEND_HOME_PATH/compiler/ccec_compiler/bin/bisheng`，而不是
`$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng`。CATCCOS 的 CMake 会同时探测上述两种路径；若仍无法找到，可在 CMake 配置时显式传入 `-DCCEC=/path/to/bisheng`。

## 🚀 C++ 快速上手

以下步骤在两张卡上运行 `matmul_allreduce`。

1. 安装 Python 依赖

  在 CATCCOS 根目录下执行：

  ```bash
  python3 -m pip install -r requirements.txt
  ```

2. 配置环境变量(可选)

  ```bash
  # 用于统一配置 CANN、SHMEM、CATLASS 相关环境变量（默认使用Atlas A2系列产品的SHMEM构建配置）
  source ./examples/utils/setup.sh

  # Ascend 950PR&950DT系列产品的算子需指定 SoC 类型（首次编译 SHMEM 时生效）
  source ./examples/utils/setup.sh -soc_type Ascend950
  ```

注意：
- 配置环境变量时，若 CANN 未安装到默认路径，需先配置 `ASCEND_HOME_PATH` 环境变量。
- 若 conda 安装 CANN 后将默认 `python3` 升级到 3.13 或更高版本，请新建并激活 Python 3.10 到 3.12 的环境后再执行 `python3 -m pip install -r requirements.txt`。
- `bisheng`（clang 15.x）在 aarch64 上可能自动选择系统中最高版本的 GCC 后端，而不一定跟随 `update-alternatives`。若系统存在 GCC 14，请同时安装匹配的标准库开发包，例如 `sudo apt install libstdc++-14-dev`，否则首次构建 SHMEM 时可能出现 `fatal error: cstdint file not found` 等标准 C++ 头文件缺失错误。
- 在部分 aarch64 系统 glibc 版本上，`bisheng` 可能触发 `/usr/include/aarch64-linux-gnu/bits/math-vector.h` 中 clang 相关的 NEON/SVE 向量声明兼容性问题。建议优先使用 CANN 配套或已验证的 OS / glibc 环境；若本地开发环境暂时无法调整，可通过在编译 include 路径前置一个本地 `bits/math-vector.h` 兼容 stub 作为临时规避，迁移到正式环境前应移除该 workaround。
- 若使用 `examples` 下的编译脚本，可跳过此步骤（各算子 `build.sh` 会自动 source 并传入所需参数）。
- `setup.sh` 的编译选项仅在 **首次** 构建 SHMEM（`3rdparty/shmem/install` 不存在）时生效；切换设备型号需删除该目录后重新执行，例如：
  ```bash
  rm -rf 3rdparty/shmem/install
  source ./examples/utils/setup.sh -soc_type Ascend950
  ```

3. 编译算子样例
进入examples下对应的算子目录并执行编译脚本，即可编译examples中的kernel代码。

```bash
cd examples/matmul_allreduce
bash scripts/build.sh
```

4. 执行算子样例
在示例目录下执行运行脚本，执行算子样例程序。

```bash
# bash scripts/run.sh <device_list>
# device_list为选择的设备编号，以启动两卡执行任务为例
bash scripts/run.sh 0,1
```

出现如下执行结果，说明算子运行成功，精度比较通过。
```bash
error num: 0
PASS
```

## 🛠 代码检查说明
代码检查请参考[pre-commit-guide.md](./docs/zh/pre-commit-guide.md)文档。
