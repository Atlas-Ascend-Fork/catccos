# Ascend 950 AllGather + MatMul（HCCL）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡沿行拼接所有来源的 A，使用本卡权重 B 做矩阵乘。目标卡 `j` 的第 `i` 个行块满足 `C_j[i*M:(i+1)*M, :] = A_i @ B_j`。每轮每卡最多贡献 `m0 × commInterval = 128 × 3 = 384` 行，最后一轮按剩余行数传输。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | HCCL 的 CCU AllGather。`Arch::Ascend950HcommComm` 调用 HCCL 高阶 API，将结果写入本卡双缓冲工作区。通信完成后通知矩阵核读取当前缓冲区。该路径无需通过 `GetWindowsInAddr`、`GetRankDim` 访问对端窗口。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状，矩阵均按行存储。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡贡献的行块。 |
| `B` | 输入 | `[K, N]` | FP16 | 本卡权重，不参与通信。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 每个来源占 M 行，按来源 rank 递增排列。 |

## 使用约束

- 单机使用 1 至 16 张卡。`M`、`K`、`N` 均为正整数，各卡形状一致。
- [Host 侧算子](op_host/all_gather_matmul_hccl.cpp)将 MC2 服务类型注册为 `HcclServerType::CCU`。CANN 需提供 `msopgen`，运行环境需支持 `NnopbaseSetHcclServerType`。编译公共头文件仍需 SHMEM 环境。
- 每卡的工作区包含 16 MiB HCCL 窗口和 `2 × RankSize × 384 × K` 个 FP16 元素的收集缓冲区。

## 编译运行与验证

按[仓库说明](../../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

```bash
cd examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本使用 `CATLASS_ARCH=3510`。若工具包要求具体型号，在当前样例目录用下面的命令替换编译步骤。将两个默认值分别改成 `msopgen` 的产品名和 CANN 的计算单元名。

```bash
ASCEND950_NPU_MODULE=Ascend950 \
ASCEND950_COMPUTE_UNIT=ascend950 \
bash scripts/build.sh
```

编译脚本重建本样例的 `build` 目录，将自定义算子包安装到 `build/custom_opp`。运行脚本自动加载包内的 `set_env.bash`。`bash scripts/run.sh device_list` 接收逗号分隔的 NPU 编号，上例在一个进程内为设备 6 和 7 各启动一个线程。

### 结果验证

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 设置用例。脚本逐行生成各卡共用的 A 和 B，待所有线程结束后调用 [verify_result.py](../../utils/verify_result.py) 比较 `out/output.bin` 与 `out/golden.bin`。每项应显示 `PASS`。各线程写入同一路径，单次比较只能验证最终保留的文件，无法逐卡确认结果。

## 相关文档

[算子总览](../../../docs/zh/operators.md) · [`ascend950_allgather_matmul_with_local_optional_backend.hpp` 模板](../../../docs/zh/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md) · [SHMEM 后端](../ascend950_allgather_matmul_shmem/README.md)
