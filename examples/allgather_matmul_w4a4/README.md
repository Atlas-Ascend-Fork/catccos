# AllGather + MatMul（W4A4）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

沿行聚集 INT4 矩阵 A，与本卡 INT4 权重 B 相乘。按列缩放得到 FP16 中间结果，再乘以每个 token 的缩放因子，输出 BF16。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | AIV 通过 MTE GET 从对端对称内存读取打包的 INT4 数据，按来源 rank 拼接行块。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | INT4 | 行主序，每字节打包相邻两个元素。 |
| `B` | 输入 | `[K, N]` | INT4 | 本卡权重，按 `zN` 布局重排。 |
| `scale` | 输入 | `[N]` | UINT64 | 逐列缩放因子的编码。 |
| `perTokenScale` | 输入 | `[RankSize × M]` | FP32 | 每个聚集后的 token 对应一个缩放因子。 |
| `D` | 输出 | `[RankSize × M, N]` | BF16 | 按来源 rank 排列的最终结果。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 当前脚本固定 `transA = transB = 0`。[数据生成器](../utils/gen_allgather_matmul_w4a4_data.py)要求 K 是 16 的倍数、N 是 64 的倍数。
- INT4 范围为 `[-8, 7]`，打包时偶数下标放在低 4 位。表中列出逻辑形状，A 和 B 的存储量分别是 `M × K / 2`、`K × N / 2` 字节。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul_w4a4
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

脚本在 `out/` 中逐卡比较 `output_rank<rank>.bin` 与 `golden_rank<rank>.bin`，校验类型为 BF16（编号 27）。每项校验均应显示 `PASS`。

## 相关文档

[`allgather_matmul_w4a4.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_w4a4.md) · [算子总览](../../docs/zh/operators.md)
