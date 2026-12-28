# AllGather + MatMul（RDMA 写）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡按来源 rank 的顺序沿行拼接 A，再与本卡 B 相乘。来源卡 `i` 的结果占用 `C[i × M : (i + 1) × M, :]`，值为 `Aᵢ × B`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | 先用 MTE 把本轮 A 搬到本卡对称内存。核间同步后，另一组 AIV 使用 RDMA WRITE 把该块写入其他卡的接收槽，跨卡同步后再计算。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡右矩阵，按行存储。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 每个来源连续占 M 行。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 构建脚本设置 `-DRDMA_TRANSPORT=1`。运行需要可用的 RDMA 通信环境和支持该传输方式的 SHMEM。脚本用本机回环地址启动各 rank。
- 增大 K 或卡数时，用 Host 的 `CheckCocTilingParams` 核对按 K 维补齐的两轮接收数据能否放入对称区。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul_rdma
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

[gen_data.py](../utils/gen_data.py) 为各卡生成相同的 A 和 B，各卡写入同一个结果文件。脚本用 [verify_result.py](../utils/verify_result.py) 比较 `out/output.bin` 与 `out/golden.bin`。每项校验均应显示 `PASS`。

## 相关文档

[`allgather_matmul_with_rdma_write.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_with_rdma_write.md) · [算子总览](../../docs/zh/operators.md)
