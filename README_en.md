# CATCCOS

[简体中文](README.md)

CATCCOS (**CA**NN **T**emplates for **C**ompute-**C**ommunication **O**verlap **S**ubroutines) provides C++ templates and a Python DSL for Ascend NPUs. Combine matrix operations and inter-device communication in a single kernel so that one block can transfer while another is being computed.

[Documentation](docs/README_en.md) · [C++ quick start](docs/en/quickstart.md) · [Python DSL quick start](docs/en/dsl/quickstart.md) · [DSL examples](python/tla_dist_dsl/README_en.md)

## 🧩 Layered Template Design

![api_level](docs/en/images/api_level.drawio.svg)

[Layered APIs](docs/en/api/api.md) · [Operators](docs/en/operators.md) · [Communication scheduling](docs/en/comm_swizzle/comm_swizzle_algorithm.md)

## 📁 Directory Structure

```text
catccos
├── 3rdparty    # Dependencies including CATLASS and SHMEM
├── docs        # Documentation (index: docs/README_en.md, operators: docs/en/operators.md)
├── examples    # Kernel usage samples
├── include     # Template header files
├── pre-commit  # Configuration files for CI code checks and automatic formatting
├── python      # TLA Dist DSL, fusion examples and tests
├── tests       # Unit tests and dynamic tiling tests
├── tools       # AscendTimer instrumentation and timing tool
└── utils       # Common helper code such as operator registration, logging, and shared memory
```

## 💻 Requirements for C++ Examples

See the [DSL build guide](docs/en/dsl/build.md) for the Python toolchain and hardware requirements.

- Hardware platforms:
  - **CPU**: `aarch64`/`x86_64`
  - **NPU**: Atlas A2 products, Atlas A3 products, and Ascend 950PR&950DT products
  - For the specific hardware support scope of each operator, see the "Hardware Platform" column in [Operator Overview](docs/en/operators.md).

  When installing CANN, refer to [CANN Quick Installation](https://www.hiascend.com/cann/download?versionId=794&ids=d803%2Ch0501%2Ch0601%2Ch0703&currentTab=1), download the required software package by version, product series, CPU architecture, and operating system, and run the installation command provided on the page. If you are not sure about the product series, click “我不知道硬件信息” (I do not know the hardware information) on the page and follow the prompts to confirm.

- Software versions:
  - `gcc >= 7.5, < 13` (tested with `7.5`, `8.3`, `9.3`, and `11.4`; version 9.3 or later is recommended.)
  - When building samples with the default Unix Makefiles generator, `CMake >= 3.20` is required (the kernel build rules use `DEPFILE`).
  - `python >= 3.10, < 3.13` (the NumPy and SciPy versions currently constrained by `requirements.txt` do not support Python 3.13.)

- CANN versions:

| CANN package type | Version requirement      | How to obtain                                                                                          |
| ----------------- | ------------------------ | ------------------------------------------------------------------------------------------------------ |
| Community edition | 8.5.0.alpha002 and later | [Community CANN package download](https://www.hiascend.com/developer/download/community/result?cann=8.5.0.alpha002) |
| Commercial edition| 8.5.0 and later          | Contact the corresponding Support/SupportE                                                            |

- Install the CANN development kit package:
```bash
chmod +x Ascend-cann-toolkit_<version>_linux-<arch>.run
./Ascend-cann-toolkit_<version>_linux-<arch>.run --install
```

If CANN is installed through conda, the toolchain directory layout may differ from that of a `.run` installation: `bisheng` may be located in
`$ASCEND_HOME_PATH/compiler/ccec_compiler/bin/bisheng` instead of
`$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng`. The CMake scripts of CATCCOS probe both paths. If they still cannot be found, pass `-DCCEC=/path/to/bisheng` explicitly during CMake configuration.

## 🚀 C++ Quick Start

The following steps run `matmul_allreduce` on two devices.

1. Install Python dependencies

  Run the following command in the root directory of CATCCOS:

  ```bash
  python3 -m pip install -r requirements.txt
  ```

2. Configure environment variables (optional)

  ```bash
  # Configures the CANN-, SHMEM-, and CATLASS-related environment variables in one place (uses the SHMEM build configuration for Atlas A2 products by default)
  source ./examples/utils/setup.sh

  # Operators for Ascend 950PR&950DT products require an explicit SoC type (takes effect when SHMEM is compiled for the first time)
  source ./examples/utils/setup.sh -soc_type Ascend950
  ```

Note:
- When configuring environment variables, if CANN is not installed in the default path, set the `ASCEND_HOME_PATH` environment variable first.
- If installing CANN through conda upgrades the default `python3` to 3.13 or later, create and activate a Python 3.10 to 3.12 environment before running `python3 -m pip install -r requirements.txt`.
- On aarch64, `bisheng` (clang 15.x) may automatically select the highest-version GCC backend in the system instead of following `update-alternatives`. If the system has GCC 14, install the matching standard library development package as well, for example `sudo apt install libstdc++-14-dev`. Otherwise, standard C++ header missing errors such as `fatal error: cstdint file not found` may occur when SHMEM is built for the first time.
- On some aarch64 glibc versions, `bisheng` may trigger clang-related NEON/SVE vector declaration compatibility issues in `/usr/include/aarch64-linux-gnu/bits/math-vector.h`. It is recommended that you use the OS/glibc environment that comes with CANN or has been verified first. If the local development environment cannot be adjusted for the moment, place a local `bits/math-vector.h` compatibility stub ahead of the compilation include path as a temporary workaround. Remove the workaround before moving to the production environment.
- If you use the build scripts under `examples`, skip this step (the `build.sh` of each operator automatically sources it and passes the required parameters).
- The build options of `setup.sh` take effect only when SHMEM is built for the **first** time (`3rdparty/shmem/install` does not exist). To switch the device model, delete this directory and run the script again, for example:
  ```bash
  rm -rf 3rdparty/shmem/install
  source ./examples/utils/setup.sh -soc_type Ascend950
  ```

3. Build the operator sample
Enter the operator directory under examples and run the build script to build the kernel code in examples.

```bash
cd examples/matmul_allreduce
bash scripts/build.sh
```

4. Run the operator sample
Run the run script in the sample directory to execute the operator sample program.

```bash
# bash scripts/run.sh <device_list>
# device_list is the list of device IDs to use. For example, the following command runs the task on two devices.
bash scripts/run.sh 0,1
```

The following output indicates that the operator runs successfully and the accuracy comparison passes.
```bash
error num: 0
PASS
```

## 🛠 Code Check
For code check, refer to [pre-commit-guide.md](./docs/en/pre-commit-guide.md).
