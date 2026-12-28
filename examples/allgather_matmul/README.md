# AllGather + MatMul

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡按来源 rank 的顺序沿行拼接 A，再与本卡 B 相乘。来源卡 `i` 的结果占用 `C[i × M : (i + 1) × M, :]`，值为 `Aᵢ × B`。

以两卡、`M = 1024`、`K = 256`、`N = 1024` 为例，每卡的 C 为 `[2048, 1024]`。`m0 = 128`、`commInterval = 3` 时，每个来源分三轮发送 384、384、256 行，接收槽按 0、1、0 轮换。详见[双卡分轮图与乒乓流水](../../docs/zh/design/pipeline.md)。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品（例如 Atlas 800T A2 和 Atlas 800T A3） | AIV 通过 MTE PUT 把 A 的行块写入其他卡的 SHMEM 接收区。AIC 可直接读取本卡 A，再计算已收齐的远端行块。 |

![两卡 AllGather MatMul 的分轮数据流](../../docs/zh/images/allgather_matmul.svg)

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡右矩阵，按行存储。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 每个来源连续占 M 行。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- B 按行存储。若 `N` 不是 256 的倍数或 `N ≥ 65536`，Host 选择带 B 补齐的模板，输入文件仍按原始形状提供。
- 增大 K 或卡数时，用 Host 的 `CheckCocTilingParams` 核对按 K 维补齐的两轮接收数据能否放入对称区。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

[gen_data.py](../utils/gen_data.py) 为各卡生成相同的 A 和 B，各卡写入同一个结果文件。脚本用 [verify_result.py](../utils/verify_result.py) 比较 `out/output.bin` 与 `out/golden.bin`。每项校验均应显示 `PASS`。

### PyTorch 扩展（可选）

安装匹配的 `torch` 和 `torch_npu` 后，在样例目录执行以下命令。`run_python.sh` 根据列表长度确定卡数，Python 按 rank 选择可见设备。下例用 `ASCEND_RT_VISIBLE_DEVICES` 将物理设备 6、7 映射为 0、1。

```bash
bash scripts/build_python.sh
ASCEND_RT_VISIBLE_DEVICES=6,7 bash scripts/run_python.sh 0,1
```

## 相关文档

[`allgather_matmul_with_local_mm_opt.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) · [算子总览](../../docs/zh/operators.md)
