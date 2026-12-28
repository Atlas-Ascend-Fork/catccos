# AllGather + MatMul + Dequant

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡按来源顺序聚集 INT8 矩阵 A，与本卡 B 相乘。用 INT32 累加，再由 Fixpipe 按列反量化并输出 FP16。

`D = FP16((AllGather(A) × B) ⊙ scale)`，其中 `⊙` 表示按列广播相乘，`scale` 取解码后的值。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | AIV 用 MTE PUT 将 INT8 行块写入各卡的 SHMEM 对称区。两级缓冲轮换，每轮最多聚集每个来源的 `128 × 3 = 384` 行。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | INT8 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | INT8 | 本卡右矩阵，按行存储。 |
| `scale` | 输入 | `[N]` | UINT64 | Fixpipe 使用的逐列缩放因子编码。 |
| `D` | 输出 | `[RankSize × M, N]` | FP16 | 按来源 rank 排列的反量化结果。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 使用生成器提供的 `scale_gm.bin`，每列按 `uint64_t` 存储。每卡对称区需容纳两轮按 K 维补齐的 INT8 分片。
- `N` 不是 512 的倍数或 `N ≥ 65536` 时，Host 为 B 选择带补齐的实现。B 文件仍为 `[K, N]`。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul_dequant
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

脚本在 `out/` 生成各卡的 `a_gm_rank<rank>.bin` 和 `b_gm_rank<rank>.bin`，逐卡比较 `output_rank<rank>.bin` 与 `golden_rank<rank>.bin`。每项校验均应显示 `PASS`。

## 相关文档

[`allgather_matmul_dequant.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_dequant.md) · [算子总览](../../docs/zh/operators.md)
