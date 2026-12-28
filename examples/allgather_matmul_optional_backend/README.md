# AllGather + MatMul 可选通信后端

[English](README_en.md)

四个样例使用相同的 FP16 计算。每卡贡献 `[M, K]` 的 A，按来源 rank 顺序聚集后与本卡 `[K, N]` 的 B 相乘，每卡得到 `[RankSize × M, N]` 的 C。`RankSize` 为参与通信的总卡数。

## 选择样例

| 支持机型 | 后端 | 通信路径 | 单机脚本上限 | 样例 |
| --- | --- | --- | --- | --- |
| Atlas A2 / A3 | SHMEM | MTE PUT 写入对端对称区 | 8 卡 | [allgather_matmul_shmem](allgather_matmul_shmem/README.md) |
| Atlas A3 系列产品 | HCCL | MTE PUT 写入对端 HCCL 窗口 | 16 卡 | [allgather_matmul_hccl](allgather_matmul_hccl/README.md) |
| Ascend 950PR&950DT 系列产品 | SHMEM | MTE PUT 写入对端对称区 | 8 卡 | [ascend950_allgather_matmul_shmem](ascend950_allgather_matmul_shmem/README.md) |
| Ascend 950PR&950DT 系列产品 | HCCL | CCU 执行 HCCL AllGather，结果写入本卡工作区 | 16 卡 | [ascend950_allgather_matmul_hccl](ascend950_allgather_matmul_hccl/README.md) |

## 代码组织

```text
allgather_matmul_optional_backend/
├── allgather_matmul_shmem/                 # SHMEM + MTE PUT 变体
├── ascend950_allgather_matmul_shmem/       # Ascend 950 SHMEM 变体
├── allgather_matmul_hccl/                  # HCCL 自定义算子变体
└── ascend950_allgather_matmul_hccl/        # Ascend 950 HCCL 变体
```

## 编译、运行与验证

按[快速上手](../../docs/zh/quickstart.md)准备环境。从仓库根目录进入上表所选的子目录。以下用 Atlas A2 / A3 的 SHMEM 变体演示双卡运行。

```bash
cd examples/allgather_matmul_optional_backend/allgather_matmul_shmem
bash scripts/build.sh
bash scripts/run.sh 0,1
```

SHMEM 变体通过仓库 CMake 目标构建。HCCL 变体使用子目录的独立构建脚本，借助 `msopgen` 生成自定义算子包。运行脚本读取各自的 `scripts/test_shapes.csv`，每组校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [Atlas A2 / A3 Kernel 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md) · [Ascend 950 Kernel 模板](../../docs/zh/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md)
