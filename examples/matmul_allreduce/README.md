# MatMul + AllReduce

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡先计算本卡矩阵乘，再对所有卡的结果逐元素求和。每张卡都得到完整的 `D = Σᵢ (Aᵢ × Bᵢ)`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | AIC 分块计算矩阵乘，AIV 通过 MTE GET 读取其他卡 SHMEM 中的部分结果，累加后写入本卡输出。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡右矩阵，按行存储。 |
| `D` | 输出 | `[M, N]` | FP16 | 各卡相同的求和结果。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 各卡需支持 SHMEM 互访。Host 按 AIC 核数、通信间隔和卡数检查每轮通信所需的对称区容量。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/matmul_allreduce
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

rank 0 将完整结果保存为 `out/output.bin`，脚本用 [verify_result.py](../utils/verify_result.py) 与 `out/golden.bin` 中的 FP32 参考值比较。每项校验均应显示 `PASS`。

## 相关文档

[`matmul_allreduce.hpp` 模板](../../docs/zh/api/dgemm/kernel/matmul_allreduce.md) · [算子总览](../../docs/zh/operators.md)
