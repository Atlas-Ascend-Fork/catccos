# AllGather + MatMul（远端读）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡按来源 rank 的顺序沿行拼接 A，再与本卡 B 相乘。来源卡 `i` 的结果占用 `C[i × M : (i + 1) × M, :]`，值为 `Aᵢ × B`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | 各卡先把 A 放入 SHMEM 供对端读取。AIV 使用 MTE GET 拉取所需行块，AIC 从本卡缓冲区读取并计算。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡右矩阵，按行存储。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 每个来源连续占 M 行。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 对称区须同时容纳本卡 A 的暂存副本和两轮接收数据，K 维按 `Catlass::BYTE_PER_FRACTAL / sizeof(fp16_t)` 个元素向上对齐。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul_remote_read
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

[gen_data.py](../utils/gen_data.py) 为各卡生成相同的 A 和 B，各卡写入同一个结果文件。脚本用 [verify_result.py](../utils/verify_result.py) 比较 `out/output.bin` 与 `out/golden.bin`。每项校验均应显示 `PASS`。

### 切换本卡计算路径

默认值 `0` 将所有来源的 A 都搬到 `gmSymmetric` 再计算。设为 `1` 后，AIC 直接读取本卡 `gmA`，只对其他来源执行远端读。修改选项后重新编译。

```bash
# 与默认构建等价
bash scripts/build.sh -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=0
# 切换到本卡直读
bash scripts/build.sh -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=1
bash scripts/run.sh 0,1
```

`build.sh` 将选项传给 CMake，后者通过 `COMPILE_DEFINITIONS` 传给 [Device 配置](allgather_matmul_remote_read_device.h)。运行日志中的 `[TEST] ALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT: 0` 或 `1` 标识当前变体。

## 相关文档

[`allgather_matmul_with_remote_read.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_with_remote_read.md) · [`allgather_matmul_with_remote_read_local_mm_opt.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.md) · [算子总览](../../docs/zh/operators.md)
