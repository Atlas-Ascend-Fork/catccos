# Ascend 950 Quant + AllGather

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡用一个缩放因子将 BF16 输入量化为 HiF8，随后收集所有 rank 的量化结果。每卡都得到相同的输出，其中第 i 段为 `Y[i*S:(i+1)*S] = HiF8(X_i × scale[0])`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE GET。量化子核将数据写入本卡 SHMEM 对称区，通信子核等待就绪标志后逐个读取各来源的分块。 |

## 样例参数说明

`RankSize` 为卡数，`S = M × K × N` 为每卡输入元素数。样例按一维连续数组处理数据。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `X` | 输入 | `[S]` | BF16 | 本卡输入。 |
| `scale` | 输入 | `[1]` | FP32 | 本卡所有元素共用的乘数，样例各卡取值相同。 |
| `Y` | 输出 | `[RankSize × S]` | HiF8 | 按来源 rank 递增排列，每段 S 个值。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- Host 检查每核处理量，`ceil(S/RankSize)` 不能超过 `(2^20 − 1) × 2^20` 个元素。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。生成 HiF8 数据需要 `en_dtypes.hifloat8`。从仓库根目录执行以下命令。

```bash
cd examples/ascend950_quant_allgather
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list`。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。逐卡比较 `rank_<rank>_output.bin` 和 `rank_<rank>_golden.bin`。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`quant_allgather.hpp` 模板](../../docs/zh/api/comm/kernel/quant_allgather.md)
