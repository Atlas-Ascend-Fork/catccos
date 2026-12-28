# AllToAllV + GroupedMatMul

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡提供 M 行已按目标专家分组的 token。先按计数表交换行块，再按本地专家分组，每组乘以自己的权重矩阵。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | 本卡通过 MTE PUT 将各专家的输入行块写入目标卡的 SHMEM，目标卡按本地专家和来源 rank 顺序计算。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。`E` 为专家总数，`L = E / RankSize` 为每卡专家数。`T` 是所有来源分配给本卡专家的行数之和。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 按目标专家分组的输入。 |
| `B` | 输入 | `[L, K, N]` | FP16 | 每个本地专家一份行主序权重。 |
| `localTokensPerExpert` | 输入 | `[E]` | INT32 | 本卡作为来源，分配给各全局专家的行数。 |
| `globalTokensPerLocalExpert` | 输入 | `[RankSize, L]` | INT32 | 各来源分配给本卡每个专家的行数。 |
| `C` | 输出 | `[T, N]` | FP16 | 本地专家的有效输出，按专家分组。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- `E` 须为 `RankSize` 的正整数倍。计数为非负整数，每个来源分配给所有专家的行数之和为 M。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/alltoallv_grouped_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

脚本用法为 `bash scripts/run.sh <device_list> [ep_size] [expert_num]`。`device_list` 为逗号分隔的设备编号列表。`ep_size` 默认为 2，需与设备数相同。`expert_num` 默认为 4，上例使用 8 个专家。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

使用 4 卡或 8 卡时，必须显式传入匹配的 `ep_size`，例如 `bash scripts/run.sh 0,1,2,3 4 8`。

### 结果验证

脚本逐卡比较 `output/output_<rank>.bin` 与 `output/golden_<rank>.bin`。每个文件按 `RankSize × M` 行保存，前 T 行有效，其余补零。每项校验均应显示 `PASS`。

## 相关文档

[`alltoallv_grouped_matmul.hpp` 模板](../../docs/zh/api/dgemm/kernel/alltoallv_grouped_matmul.md) · [算子总览](../../docs/zh/operators.md)
