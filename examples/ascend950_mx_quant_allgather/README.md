# Ascend 950 MX Quant + AllGather

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

沿 N 轴每 32 个值动态计算一个 MX 缩放因子，将本地 BF16 矩阵量化为 FP8 或 FP4。所有 rank 按来源卡号沿行拼接量化数据及缩放因子，行号一一对应。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE GET。量化子核把两类结果写入 SHMEM 对称区，通信子核分别读取量化数据和缩放因子。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `X` | 输入 | `[M, N]` | BF16 | 每行独立分组，按行存储。 |
| `Y` | 输出 | `[RankSize × M, N]` | MXFP8 / MXFP4 | 每个来源贡献 M 行。FP4 每字节存放两个值。 |
| `MxScale` | 输出 | `[RankSize × M, N/32]` | FP8 E8M0 | 每组一个缩放因子。 |

## 使用约束

- `M` 和 `N` 为正整数，`N` 能被 64 整除（MX 缩放因子组数 `N / 32` 须为偶数）。测试文件按 `M,K,N` 记录，`K` 为占位参数，样例取 1。
- 运行脚本最多支持 8 卡。各 rank 必须选用相同的量化格式，运行参数 `dtype` 决定调用哪个可执行文件。

## 支持的量化格式

| 格式 | ElementOutput 类型 | PACK_RATIO | target_emax | 编译宏 |
|------|-------------------|------------|-------------|--------|
| MXFP8 E4M3 | `float8_e4m3_t` | 1 | 8 | `MX_QUANT_DTYPE=0` |
| MXFP8 E5M2 | `float8_e5m2_t` | 1 | 15 | `MX_QUANT_DTYPE=1` |
| MXFP4 E2M1 | `float4_e2m1x2_t` | 2 | 2 | `MX_QUANT_DTYPE=2` |
| MXFP4 E1M2 | `float4_e1m2x2_t` | 2 | 0 | `MX_QUANT_DTYPE=3` |

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 并准备好 Python 环境。从仓库根目录构建全部格式，进入样例目录运行双卡测试。构建脚本会清空仓库根目录的 `build/`，请先保留需要的构建产物。

```bash
cd examples/ascend950_mx_quant_allgather
bash scripts/build.sh
bash scripts/run.sh 0,1
```

### 使用已有 CMake 构建目录

以下命令在仓库根目录运行，要求已为 Ascend 950 完成 CMake 配置。要构建所有目标，可执行

```bash
cmake --build build
```

构建指定格式：

```bash
cmake --build build --target ascend950_mx_quant_allgather              # fp8_e4m3 (默认)
cmake --build build --target ascend950_mx_quant_allgather_e5m2         # fp8_e5m2
cmake --build build --target ascend950_mx_quant_allgather_fp4_e2m1     # fp4_e2m1
cmake --build build --target ascend950_mx_quant_allgather_fp4_e1m2     # fp4_e1m2
```

构建产物位于 `build/bin/` 目录。

### 测试不同量化格式

以下命令在样例目录运行，设备编号以逗号分隔。

```bash
# 用法: bash scripts/run.sh <device_id_list> [dtype]

# 测试 fp8_e4m3 (默认)
bash scripts/run.sh 0,1

# 测试 fp8_e5m2
bash scripts/run.sh 0,1 fp8_e5m2

# 测试 fp4_e2m1
bash scripts/run.sh 0,1 fp4_e2m1

# 测试 fp4_e1m2
bash scripts/run.sh 0,1 fp4_e1m2
```

运行脚本逐卡按字节比较量化数据和缩放因子。每卡都应出现 `quant: PASS` 和 `mxscale: PASS`，最后显示 `All test cases passed successfully!`。

### 手动运行

以下命令在仓库根目录运行，仅演示 rank 0 的量化结果检查。逐卡校验两类输出请使用 `run.sh`。

```bash
source 3rdparty/shmem/install/set_env.sh

# 1. 生成 golden 数据
python3 examples/utils/gen_mx_quant_allgather_data.py \
    --rankSize 2 -m 512 -n 512 -k 1 \
    --block_size 32 --dtype fp8_e4m3 --data_dir ./out

# 2. 多进程启动 (以 2 卡为例)
EXEC_BIN=build/bin/ascend950_mx_quant_allgather
IPPORT="tcp://127.0.0.1:8789"
${EXEC_BIN} 2 0 ${IPPORT} 512 512 1 ./out 0,1 &
${EXEC_BIN} 2 1 ${IPPORT} 512 512 1 ./out 0,1 &
wait

# 3. 验证结果
python3 -c "
import numpy as np
a = np.fromfile('./out/rank_0_output.bin', dtype=np.uint8)
b = np.fromfile('./out/rank_0_golden.bin', dtype=np.uint8)
if a.size != 2 * m * n or a.size != b.size:
    raise SystemExit('quant: FAIL (size mismatch)')
diff = np.where(a != b)[0]
print(f'quant: {\"PASS\" if len(diff)==0 else \"FAIL\"} ({len(a)-len(diff)}/{len(a)} matched)')
"
```

### 测试用例配置

测试形状定义在 [scripts/test_shapes.csv](scripts/test_shapes.csv)，格式为：

```text
M,K,N
8192,1,1024
8190,1,1024
```

## 架构概览

```text
┌──────────────────────────────────────────────────────────┐
│  Kernel: MxQuantAllGather                                │
│                                                          │
│  Subcore 1 (Quant)          Subcore 0 (Comm)             │
│  ┌──────────────────┐       ┌──────────────────────┐     │
│  │ CommBlockMxQuant  │──────▶│ BlockAllGather       │     │
│  │ bf16 → fp8/fp4   │ IPC   │ (quant data copy)    │     │
│  │ + MxScale (E8M0) │ sync  │                      │     │
│  │                  │──────▶│ BlockScaleGather     │     │
│  │                  │       │ (scale data copy)    │     │
│  └──────────────────┘       └──────────────────────┘     │
│                                                          │
│  同步: aclshmem_fence() + aclshmemx_signal_op()         │
│  反压: aclshmem_signal_wait_until()                      │
└──────────────────────────────────────────────────────────┘
```

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`mx_quant_allgather.hpp` 模板](../../docs/zh/api/comm/kernel/mx_quant_allgather.md)
