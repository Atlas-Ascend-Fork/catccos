# Ascend 950 MatMul + AllToAll

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

先在每卡计算 `C_i = A_i @ B`，再沿 M 轴把 C 均分为 RankSize 段。令 `h = M/RankSize`，rank `j` 取每个来源 i 的第 j 段，得到 `D_j[i*h:(i+1)*h, :] = C_i[j*h:(j+1)*h, :]`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE GET。目标卡从各来源的对称区读取结果行块，按来源顺序拼接。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 各卡独立的左矩阵。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡权重，样例各卡使用相同数据。 |
| `D` | 输出 | `[M, N]` | FP16 | 每个来源贡献 M/RankSize 行，保留全部 N 列。 |

`A`、`B` 和输出矩阵均采用 `RowMajor`（行主序）连续存储。

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- `M` 必须能被 `RankSize` 整除，运行脚本跳过无法均分的用例。
- Host 检查 `AIC 核数 × commInterval` 能否被 `RankSize` 整除，样例的 `commInterval` 为 10。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

构建脚本会清空仓库根目录的 `build/`，请先保留需要的构建产物。

```bash
cd examples/ascend950_matmul_alltoall
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list`。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。每个 rank 的 `output_<rank>.bin` 都要与对应的 `golden_<rank>.bin` 比较通过。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_matmul_alltoall.hpp` 模板](../../docs/zh/api/dgemm/kernel/ascend950_matmul_alltoall.md)
