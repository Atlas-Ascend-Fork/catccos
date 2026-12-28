# Ascend 950 MXFP4 AllToAllV + GroupedMatMul

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡先按全局专家编号切分输入行，把各段发给对应的专家卡。接收方按本地专家、来源 rank 的顺序拼接，再对每个专家 e 计算 `C_e = A_e @ B_e`。同一专家收到的行数可以随来源变化。各专家的矩阵乘均使用沿 K 轴分组的 MX 缩放因子。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE PUT。各卡按计数表把 A 的连续行块写入目标卡的对称区。`aScale` 随对应的 A 一起发送，`bScale` 留在专家卡。 |

## 样例参数说明

`RankSize` 为卡数，`E` 为全局专家数，`P` 为专家并行度（`ep_size`），每卡持有 `L = E/P` 个专家。下表给出每卡逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | MXFP4 E2M1 | 按全局专家顺序排列的 M 个 token。 |
| `B` | 输入 | `[L, K, N]` | MXFP4 E2M1 | 每个本地专家一张 K × N 权重矩阵。 |
| `aScale` | 输入 | `[M, K/32]` | FP8 E8M0 | A 每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `bScale` | 输入 | `[L, K/32, N]` | FP8 E8M0 | B 每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `localTokensPerExpert` | 输入 | `[E]` | INT32 | 本卡发给各全局专家的行数，合计 M。 |
| `globalTokensPerLocalExpert` | 输入 | `[RankSize, L]` | INT32 | 各来源发给本地各专家的行数，合计 T。 |
| `C` | 输出 | `[T, N]` | FP16 | 容量为 RankSize × M 行，前 T 行有效，按本地专家编号排列。 |

`A`、`B` 和输出矩阵均采用 `RowMajor`（行主序）连续存储。输出表中的 Shape 是逻辑有效形状，底层缓冲区和落盘文件按上限 `RankSize × M` 行分配。

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- 按样例用法将 `ep_size` 设为卡数，`expert_num` 必须是 `ep_size` 的正整数倍。两张计数表应描述同一批 token 的路由。
- T 随路由变化。每个专家的矩阵乘行数为 `globalTokensPerLocalExpert` 对应列的和。
- Host 内存分配要求 `K` 必须为 64 的倍数。相邻两组缩放因子成对存储，`aScale` 和 `bScale` 的存储形状分别为 `[M, K/64, 2]` 和 `[L, K/64, N, 2]`。
- FP4 数据每字节存放两个值。按行打包时，`N` 也应为偶数。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

构建脚本会清空仓库根目录的 `build/`，请先保留需要的构建产物。

```bash
cd examples/ascend950_fp4_mx_alltoallv_grouped_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list [ep_size] [expert_num]`。`ep_size` 默认为 2，`expert_num` 默认为 4。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

使用 4 卡或 8 卡时，必须显式传入匹配的 `ep_size`，例如 `bash scripts/run.sh 0,1,2,3 4 8`。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。每个 rank 的 `output_<rank>.bin` 都要与对应的 `golden_<rank>.bin` 比较通过。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`mx_alltoallv_group_matmul.hpp` 模板](../../docs/zh/api/dgemm/kernel/mx_alltoallv_group_matmul.md)
