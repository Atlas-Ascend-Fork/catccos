# AllGather + MatMul（HCCL 后端）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡按来源 rank 的顺序沿行拼接 A，再与本卡 B 相乘。来源卡 `i` 的结果占用 `C[i × M : (i + 1) × M, :]`，值为 `Aᵢ × B`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A3 系列产品 | Host 用 `HcclCommInitAll` 建立通信域，每卡一个线程。`Arch::HcclComm<16>` 提供 HCCL 窗口和同步接口，AIV 通过 MTE PUT 将 A 分块写入对端窗口。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡右矩阵，按行存储。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 每个来源连续占 M 行。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 16 个 rank。
- [构建配置](CMakeLists.txt)和 [Host 注册](op_host/all_gather_matmul_hccl.cpp)均指定 `ascend910_93`。请准备支持该型号的 CANN、HCCL 和 `msopgen`。
- 使用本目录的独立构建脚本。它会重建此处的 `build/`，生成自定义算子包并安装到 `build/custom_opp/`。运行脚本自动加载该目录中的环境。

## 编译运行与验证

按[仓库说明](../../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul_optional_backend/allgather_matmul_hccl
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list>`。`device_list` 为逗号分隔的设备编号列表。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

[gen_data.py](../../utils/gen_data.py) 为各卡生成相同的 A 和 B，各卡写入同一个结果文件。脚本用 [verify_result.py](../../utils/verify_result.py) 比较 `out/output.bin` 与 `out/golden.bin`。每项校验均应显示 `PASS`。

## 相关文档

[`allgather_matmul_with_local_optional_backend.hpp` 模板](../../../docs/zh/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) · [算子总览](../../../docs/zh/operators.md)
