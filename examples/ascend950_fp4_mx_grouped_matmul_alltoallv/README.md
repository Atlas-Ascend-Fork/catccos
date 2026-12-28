# Ascend 950 MXFP4 GroupedMatMul + AllToAllV

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡对本地各专家的输入分组计算 `C_e = A_e @ B_e`。每个专家的结果按目标 rank 切成不同长度的行块，经 AllToAllV 交换后，各目标卡按全局专家顺序拼接。各专家的矩阵乘均使用沿 K 轴分组的 MX 缩放因子。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE GET。接收方根据计数表从各专家卡的对称区读取本卡需要的结果行块。 |

## 样例参数说明

`RankSize` 为卡数，`E` 为全局专家数，`P` 为专家并行度（`ep_size`），每卡持有 `L = E/P` 个专家。下表给出每卡逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | MXFP4 E2M1 | 先按本地专家分组，每组内按目标 rank 排列。 |
| `B` | 输入 | `[L, K, N]` | MXFP4 E2M1 | 每个本地专家一张 K × N 权重矩阵。 |
| `aScale` | 输入 | `[M, K/32]` | FP8 E8M0 | A 每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `bScale` | 输入 | `[L, K/32, N]` | FP8 E8M0 | B 每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `localTokensPerExpert` | 输入 | `[E]` | INT32 | 本卡将从各全局专家接收的行数。 |
| `globalTokensPerLocalExpert` | 输入 | `[RankSize, L]` | INT32 | 本地各专家发往各目标的行数，首维为目标 rank。 |
| `D` | 输出 | `[T, N]` | FP16 | 容量为 RankSize × M 行，有效行数为本卡接收计数之和。 |

`A`、`B` 和输出矩阵均采用 `RowMajor`（行主序）连续存储。输出表中的 Shape 是逻辑有效形状，底层缓冲区和落盘文件按上限 `RankSize × M` 行分配。

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- 按样例用法将 `ep_size` 设为卡数，`expert_num` 必须是 `ep_size` 的正整数倍。两张计数表应描述同一批 token 的路由。
- 生成脚本为每个目标 rank 分配 `M/RankSize` 行，需使 `M` 能被 `RankSize` 整除。在 `P = RankSize` 时每卡输出的前 M 行有效。
- Host 检查 `AIC 核数 × commInterval` 能否被 `RankSize` 整除，样例的 `commInterval` 为 10。
- 按样例数据脚本取 `K` 为 64 的倍数。相邻两组缩放因子成对存储，`aScale` 和 `bScale` 的存储形状分别为 `[M, K/64, 2]` 和 `[L, K/64, N, 2]`。
- FP4 数据每字节存放两个值。按行打包时，`N` 也应为偶数。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

```bash
cd examples/ascend950_fp4_mx_grouped_matmul_alltoallv
bash scripts/build.sh
bash scripts/run.sh 0,1 2 8
```

脚本用法为 `bash scripts/run.sh device_list [ep_size] [expert_num]`。`ep_size` 默认为 2，`expert_num` 默认为 8。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

使用 4 卡或 8 卡时，必须显式传入匹配的 `ep_size`，例如 `bash scripts/run.sh 0,1,2,3 4 8`。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。每个 rank 的 `output_<rank>.bin` 都要与对应的 `golden_<rank>.bin` 比较通过。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`grouped_matmul_alltoallv_mx.hpp` 模板](../../docs/zh/api/dgemm/kernel/grouped_matmul_alltoallv_mx.md)
