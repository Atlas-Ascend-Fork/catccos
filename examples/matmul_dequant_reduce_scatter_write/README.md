# MatMul + Dequant + ReduceScatter Write

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡执行 INT8 矩阵乘，只有 rank 0 加列偏置。逐行、逐列应用缩放因子后，各卡对反量化结果求和并按行等分，每卡保留一份。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | AIV 将反量化结果通过 MTE PUT 写入目标卡的 SHMEM 分片，以 FP16 原子加完成归约。同步后，各卡将本卡分片复制到输出 D。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `x1` | 输入 | `[M, K]` | INT8 | 本卡左矩阵，按行存储。 |
| `x2` | 输入 | `[K, N]` | INT8 | 本卡右矩阵，按行存储。 |
| `scaleX1` | 输入 | `[M]` | FP32 | 每个输入行的缩放因子。 |
| `scaleX2` | 输入 | `[N]` | FP32 | 每个输出列的缩放因子。 |
| `bias` | 输入 | `[N]` | INT32 | 仅 rank 0 读取，在反量化前相加。 |
| `D` | 输出 | `[M / RankSize, N]` | FP16 | 归约后分配给本卡的连续行。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- M 为分片前的行数，`M` 和 `AIC 核数 × 10` 均须能被 `RankSize` 整除。设备间需支持跨卡 FP16 原子加。
- 双标杆生成需要可用的 `torch_npu`。输入文件包括 `x1_gm_rank<rank>.bin`、`x2_gm_rank<rank>.bin`、`scale_x1_gm.bin`、`scale_x2_gm.bin` 和 `bias_gm.bin`。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/matmul_dequant_reduce_scatter_write
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

各卡按 rank 偏移写入 `output/output.bin`。脚本通过 `verify_result.py --golden_low` 比较 FP32 标杆 `golden_fp32.bin` 和 ACLNN FP16 标杆 `golden_aclnn.bin`。每项校验均应显示 `PASS`。

### 手动启动（可选）

在样例目录调用 `../../build/bin/matmul_dequant_reduce_scatter_write rank_size rank_id ip_port M N K data_path [device_id_list]`。省略设备列表时默认使用 `0 … rank_size - 1`。

以下命令在独立目录生成 `M = 512`、`N = K = 1024` 的双标杆数据，同时启动两个 rank 后校验结果。

```bash
source ../../3rdparty/shmem/install/set_env.sh
data_path=$(mktemp -d)
python3 ../utils/gen_double_golden_data_mmdqrs.py mmdqrs 1 2 512 1024 1024 0 0 "$data_path"
for rank in 0 1; do
    ../../build/bin/matmul_dequant_reduce_scatter_write 2 "$rank" tcp://127.0.0.1:8734 512 1024 1024 "$data_path" 0,1 &
done
wait
python3 ../utils/verify_result.py "$data_path/output.bin" "$data_path/golden_fp32.bin" 1 512 1024 1024 --golden_low="$data_path/golden_aclnn.bin"
```

## 相关文档

[`matmul_dequant_reduce_scatter_write.hpp` 模板](../../docs/zh/api/dgemm/kernel/matmul_dequant_reduce_scatter_write.md) · [算子总览](../../docs/zh/operators.md)
