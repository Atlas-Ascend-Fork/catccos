# Ascend 950 Quant + AllToAll

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡将输入均分为 RankSize 段，第 j 段乘以目标卡 j 对应的缩放因子并转为 HiF8。令 `h = S/RankSize`，目标 j 接收的第 i 段为 `Y_j[i*h:(i+1)*h] = HiF8(X_i[j*h:(j+1)*h] × scale[j])`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE GET。量化子核按目标把分块写入对称区，接收方等待就绪标志后，从每个来源读取分给自己的那一段。 |

## 样例参数说明

`RankSize` 为卡数，`S = M × K × N` 为每卡输入元素数。样例按一维连续数组处理数据。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `X` | 输入 | `[S]` | BF16 | 按目标 rank 分为等长的连续区间。 |
| `scale` | 输入 | `[RankSize]` | FP32 | 每个目标 rank 一个量化乘数。 |
| `Y` | 输出 | `[S]` | HiF8 | 按来源 rank 递增排列，各来源贡献 S/RankSize 个值。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- `S` 必须能被 `RankSize` 整除，脚本按目标分段生成参考结果。
- Host 检查每核处理量，`ceil(S/RankSize)` 不能超过 `(2^20 − 1) × 2^20` 个元素。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。生成 HiF8 数据需要 `en_dtypes.hifloat8`。从仓库根目录执行以下命令。

```bash
cd examples/ascend950_quant_alltoall
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list`。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。逐卡比较 `rank_<rank>_output.bin` 和 `rank_<rank>_golden.bin`。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`quant_alltoall.hpp` 模板](../../docs/zh/api/comm/kernel/quant_alltoall.md)
