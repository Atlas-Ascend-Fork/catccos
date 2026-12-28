# Ascend 950 MXFP4 MatMul + ReduceScatter

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡计算局部乘积 `C_i = A_i @ B_i`，对相同位置的结果求和并沿 M 轴均分。令 `h = M/RankSize`，rank `j` 保留 `D_j = sum_i C_i[j*h:(j+1)*h, :]`。矩阵乘按 K 轴分组应用 A 和 B 的缩放因子。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE GET。每个 rank 从其他卡的对称区读取属于本卡的行块，在本卡累加。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | MXFP4 E2M1 | 本地左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | MXFP4 E2M1 | 本地右矩阵，按行存储。 |
| `aScale` | 输入 | `[M, K/32]` | FP8 E8M0 | A 每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `bScale` | 输入 | `[K/32, N]` | FP8 E8M0 | B 每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `D` | 输出 | `[M/RankSize, N]` | FP16 | 归约后分配给本卡的连续行块。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- 为使各卡分到等长行块，`M` 须能被 `RankSize` 整除。
- Host 检查 `AIC 核数 × commInterval` 能否被 `RankSize` 整除，样例的 `commInterval` 为 10。
- 按样例数据脚本取 `K` 为 64 的倍数。相邻两组缩放因子成对存储，`aScale` 和 `bScale` 的存储形状分别为 `[M, K/64, 2]` 和 `[K/64, N, 2]`。
- FP4 数据每字节存放两个值。按行打包时，`N` 也应为偶数。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

```bash
cd examples/ascend950_fp4_mx_matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list`。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。各卡按 rank 顺序将自己的行块写入同一个 `output.bin`，脚本用 `golden.bin` 校验拼接后的完整矩阵。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`matmul_reduce_scatter_mx_tla.hpp` 模板](../../docs/zh/api/dgemm/kernel/matmul_reduce_scatter_mx_tla.md)
