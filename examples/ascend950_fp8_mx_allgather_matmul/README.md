# Ascend 950 MXFP8 AllGather + MatMul

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡沿行拼接所有来源的 A，使用本卡权重 B 做矩阵乘。目标卡 `j` 的结果按来源 rank 递增排列，第 `i` 个行块满足 `C_j[i*M:(i+1)*M, :] = A_i @ B_j`。式中 A、B 表示按各自缩放因子反量化后的矩阵。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE PUT。各卡分别发送 A 和对应的 `aScale`，B 与 `bScale` 留在本卡。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | MXFP8 E4M3 | 本卡贡献的行块。 |
| `B` | 输入 | `[K, N]` | MXFP8 E4M3 | 本卡权重，按行存储。 |
| `aScale` | 输入 | `[M, K/32]` | FP8 E8M0 | A 每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `bScale` | 输入 | `[K/32, N]` | FP8 E8M0 | B 每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 第 i 段为来源 i 的 M 行计算结果。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- Host 内存分配要求 `K` 必须为 64 的倍数。相邻两组缩放因子成对存储，`aScale` 和 `bScale` 的存储形状分别为 `[M, K/64, 2]` 和 `[K/64, N, 2]`。
- 当前 `commNpuSplit=2`，至少使用两张卡。
- 增大 K 或卡数时，按 Host 的 `CheckCocTilingParams` 检查每轮输入块所需的对称内存。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

构建脚本会清空仓库根目录的 `build/`，请先保留需要的构建产物。

```bash
cd examples/ascend950_fp8_mx_allgather_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list`。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。每个 rank 的 `output_<rank>.bin` 都要与对应的 `golden_<rank>.bin` 比较通过。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`mx_allgather_matmul.hpp` 模板](../../docs/zh/api/dgemm/kernel/mx_allgather_matmul.md)
