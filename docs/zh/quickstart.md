# C++ 快速上手

[English](../en/quickstart.md)

用同一台服务器上的两张 NPU 运行 **MatMul + ReduceScatter**。每张卡计算本地 FP16 矩阵乘，再对两张卡的结果逐元素求和。rank 0 保留结果矩阵的上半部分，rank 1 保留下半部分。脚本将两份结果拼回完整矩阵，逐个用例校验精度。

## 1. 准备环境

请在已安装 NPU 驱动和配套 CANN toolkit的 Linux 服务器上，使用 Bash 进入 CATCCOS 的 Git 仓库根目录。准备两张支持 SHMEM 互访的空闲卡。请使用 `7.5 ≤ GCC < 13`、`CMake ≥ 3.20` 和 Python 3.10 至 3.12。版本和安装说明见[仓库 README](../../README.md)。

以下命令使用默认 CANN 安装目录。若安装在其他位置，请替换为对应的 `set_env.sh` 路径。

```bash
# CANN 8.5.0 / 9.0.0 及以上默认安装路径
# 若安装目录为 ascend-toolkit，则改为 /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/set_env.sh
npu-smi info
python3 -m pip install -r requirements.txt
```

确认 `npu-smi info` 中可用的设备编号。下例使用 `0,1`，也可替换为 `6,7` 等实际编号。

## 2. 按硬件选择样例

从仓库根目录执行对应的一组命令。编译脚本会加载 [setup.sh](../../examples/utils/setup.sh)，初始化缺失的 CATLASS、SHMEM 子模块，并在需要时编译 SHMEM。首次构建需能访问[子模块仓库](../../.gitmodules)。

### Atlas A2 / A3

```bash
cd examples/matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

### Ascend 950PR&950DT 系列产品

```bash
cd examples/ascend950_matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

Ascend 950 样例会为 SHMEM 传入 `-soc_type Ascend950`，为 CMake 传入 `-DCATLASS_BISHENG_ARCH=a5`。已有的 SHMEM 安装会被复用。切换硬件系列时，建议使用独立的仓库目录和干净的终端环境，避免复用另一系列的 SHMEM 或 CMake 缓存。

## 3. 检查结果

编译产物位于仓库根目录的 `build/bin/`。运行脚本读取样例目录中的 `scripts/test_shapes.csv`，每行按 `M,K,N` 指定形状。两个样例的默认用例相同。

| M | K | N | 双卡时每卡的输出形状 |
| --- | --- | --- | --- |
| 1792 | 768 | 1280 | `[896, 1280]` |
| 5416 | 6144 | 1408 | `[2708, 1408]` |

每个用例启动两个进程。各 rank 按行偏移写入 `output/output.bin`，随后 [verify_result.py](../../examples/utils/verify_result.py) 将拼接结果与 [gen_data.py](../../examples/utils/gen_data.py) 生成的 FP32 参考文件 `output/golden.bin` 比较。默认两组用例应各显示一次 `PASS`。若出现 `ERROR`、异常退出或缺少校验结果，请查看[常见问题](FAQ.md)。

修改 CSV 后，在样例目录重新执行 `bash scripts/run.sh 0,1`。M 必须能被卡数整除。每轮运行会清理 `output/` 中的 `.bin` 文件，保留数据时需另存。

## 4. 对照源码

| 阅读入口 | Atlas A2 / A3 | Ascend 950PR&950DT 系列产品 |
| --- | --- | --- |
| 参数、约束与命令 | [样例说明](../../examples/matmul_reduce_scatter/README.md) | [样例说明](../../examples/ascend950_matmul_reduce_scatter/README.md) |
| 设备选择、通信初始化与启动 | [main.cpp](../../examples/matmul_reduce_scatter/main.cpp) | [main.cpp](../../examples/ascend950_matmul_reduce_scatter/main.cpp) |
| 数据类型、分块与通信策略 | [Device 配置](../../examples/matmul_reduce_scatter/matmul_reduce_scatter_device.h) | [Device 配置](../../examples/ascend950_matmul_reduce_scatter/ascend950_matmul_reduce_scatter_device.h) |
| 计算与通信流水 | [Kernel 源码](../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp) | [Kernel 源码](../../include/catccos/dgemm/kernel/matmul_reduce_scatter_tla.hpp) |

[算子总览](operators.md) · [设计说明](design/README.md) · [文档索引](../README.md)
