# GroupedMatMul + AllToAllV（TLA）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡先用本地专家的权重执行分组矩阵乘，再按 token 计数表将结果送回来源卡。每个来源按全局专家顺序接收 M 行。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | AIV 通过 MTE GET 从专家所在卡的 SHMEM 读取属于本卡的结果行块。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。`E` 为专家总数，`L = E / RankSize` 为每卡专家数。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 按本地专家和来源 rank 分组的输入。 |
| `B` | 输入 | `[L, K, N]` | FP16 | 每个本地专家一份行主序权重。 |
| `localTokensPerExpert` | 输入 | `[E]` | INT32 | 本卡作为来源，分配给各全局专家的行数。 |
| `globalTokensPerLocalExpert` | 输入 | `[RankSize, L]` | INT32 | 各来源分配给本卡每个专家的行数。 |
| `C` | 输出 | `[M, N]` | FP16 | 回传给本卡的有效结果。 |

参数表中的专家侧输入 `A` 与回传结果 `C` 均按 `M` 行描述，对应样例数据脚本的均衡路由场景。一般非均衡路由时，专家输入行数是本卡专家接收总行数，回传结果行数是本卡原始发送总行数。

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- `E` 须为 `RankSize` 的正整数倍。计数为非负整数，每个来源分配给所有专家的行数之和为 M。
- 样例生成器按 `M / RankSize` 为各目标卡分配行数，M 须能被 `RankSize` 整除。Host 还要求 `AIC 核数 × 10` 能被 `RankSize` 整除。
- 默认 `remote_atomic` 使用跨卡原子加更新对端进度。若 PCIe 链路不支持跨卡原子加，可切换到 `local_atomic`，由本卡更新、对端读取。各 rank 必须使用同一策略。

默认 `scripts/test_shapes.csv` 的第二组用例使用 `M = 3124`，不能被 8 整除。8 卡运行前将该行的 `M` 调整为 8 的倍数。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/grouped_matmul_alltoallv_tla
bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

脚本用法为 `bash scripts/run.sh <device_list> [ep_size] [expert_num]`。`device_list` 为逗号分隔的设备编号列表。`ep_size` 默认为 2，需与设备数相同。`expert_num` 默认为 8，上例使用 8 个专家。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

脚本逐卡比较 `output/output_<rank>.bin` 与 `output/golden_<rank>.bin`。每个文件按 `RankSize × M` 行保存，前 M 行有效，其余补零。每项校验均应显示 `PASS`。

### 在本卡更新进度（可选）

在样例目录重新编译后再运行。

```bash
CATCCOS_ALLTOALLV_REMOTE_ATOMIC=OFF bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

## 相关文档

[`grouped_matmul_alltoallv_tla.hpp` 模板](../../docs/zh/api/dgemm/kernel/grouped_matmul_alltoallv_tla.md) · [算子总览](../../docs/zh/operators.md)
