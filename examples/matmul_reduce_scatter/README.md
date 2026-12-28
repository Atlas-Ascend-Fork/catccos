# MatMul + ReduceScatter

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡先计算 `Aᵢ × Bᵢ`，再将各卡结果逐元素求和。将归约结果沿行等分为 `RankSize` 份，rank `r` 保留第 `r` 份。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | AIV 通过 MTE GET 从各卡的 SHMEM 中读取本卡负责的行块，执行归约并写回本卡。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡右矩阵，按行存储。 |
| `D` | 输出 | `[M / RankSize, N]` | FP16 | rank `r` 保留从第 `r × (M / RankSize)` 行开始的连续分片，行号从 0 开始。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- `M` 是分片前的总行数，必须能被 `RankSize` 整除。Host 还要求 `AIC 核数 × commInterval` 能被 `RankSize` 整除，此处 `commInterval = 10`。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

各卡按行偏移将分片写入同一个 `output/output.bin`。脚本用 [verify_result.py](../utils/verify_result.py) 与完整的 `output/golden.bin` 比较。每项校验均应显示 `PASS`。

### 双标杆校验（可选）

加载 SHMEM 环境并准备可用的 `torch_npu` 后，可在样例目录用 CPU FP32 和 ACLNN FP16 两份参考结果校验同一组 CSV 用例。

```bash
source ../../3rdparty/shmem/install/set_env.sh
bash scripts/run_double_golden_verify.sh 6,7
```

## 相关文档

[`matmul_reduce_scatter.hpp` 模板](../../docs/zh/api/dgemm/kernel/matmul_reduce_scatter.md) · [算子总览](../../docs/zh/operators.md)
