# Ascend 950 MXFP8 AllToAll + MatMul（Split K，URMA）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每个来源持有 A 的一个 K 轴分片，并沿 M 轴把该分片均分给各目标卡。rank j 收集各来源的第 j 段，按来源对齐 B 的对应 K 分片，完成局部矩阵乘后沿 K 轴累加。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | UDMA PUT（URMA）。A 和 `aScale` 分别写入目标卡的对称区，B 和 `bScale` 保存在本卡。 |

## 样例参数说明

`RankSize` 为参与卡数，`localK` 为每卡输入 A 的列数，完整归约维度 `K = RankSize × localK`。下表给出每卡逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, localK]` | MXFP8 E4M3 | 按行存储，各卡持有不同 K 分片。 |
| `B` | 输入 | `[K, N]` | MXFP8 E4M3 | 列主序，在 GM 中存为 `[N, K]`。 |
| `aScale` | 输入 | `[M, localK/32]` | FP8 E8M0 | A 每行沿 localK 轴每 32 个值一组。 |
| `bScale` | 输入 | `[K/32, N]` | FP8 E8M0 | B 采用 `ColumnMajor` 存储，物理打包形状为 `[N, ceil(K/64), 2]`，每列沿完整 K 轴每 32 个值一组。 |
| `C` | 输出 | `[M/RankSize, N]` | FP16 | 本卡负责的 M/RankSize 行，已累加所有 K 分片。 |

`test_shapes.csv` 的列为 `M,localK,N`，其中 `M` 是通信前每卡的行数，输出有效行数为 `M/RankSize`，第二列是每卡 K 分片 `localK`，完整归约维度为 `fullK = RankSize × localK`。

## 使用约束

- [test_shapes.csv](scripts/test_shapes.csv) 表头是 `M,K,N`，其中第二列填写 `localK`。三个维度都为正整数。
- `M` 须能被 `RankSize` 整除，`localK` 为 512 的倍数。MX 缩放因子按相邻两组打包。
- 运行脚本最多支持 8 卡，`RankSize` 不能超过启动的 `blockNum`。

## 实现选项

| 实现 | 构建及运行选项 | 说明 |
| --- | --- | --- |
| 默认实现 | `default` | 对各 K 分片的计算结果进行累加后输出 |
| 原子累加实现 | `local_atomic` | 本地分片结果直接写入输出，其他 rank 的分片结果通过 FP16 atomic add 累加 |

原子累加实现的 FP16 舍入路径与默认实现不同。运行脚本会根据所选实现使用相应的精度基准进行校验。

## 代码组织

```text
ascend950_mxfp8_alltoall_matmul_split_k_urma/
├── ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h  # Split-K Kernel 实例化
├── ascend950_mxfp8_alltoall_matmul_split_k_urma_host.h    # Host 参数和输出布局
├── main.cpp                                               # 输入、下发和校验
└── scripts/                                               # 构建、运行和参考数据
```

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境。生成参考数据还需要 `torch_npu.npu_quant_matmul`。从仓库根目录构建并运行默认实现。

```bash
cd examples/ascend950_mxfp8_alltoall_matmul_split_k_urma
bash scripts/build.sh
bash scripts/run.sh 0,1,2,3
```

构建并运行原子累加实现：

```bash
bash scripts/build.sh local_atomic
CATCCOS_SPLIT_K_URMA_VARIANT=local_atomic bash scripts/run.sh 0,1,2,3
```

如需同时构建两种实现，可执行：

```bash
bash scripts/build.sh all
```

运行脚本的参数为逗号分隔的设备 ID 列表，例如：

```bash
bash scripts/run.sh 12,13,14,15
```

### 结果验证

`scripts/run.sh` 会为每组测试 shape 生成输入和参考结果，执行多 rank 算子，并自动完成精度校验。
默认实现使用 `golden_<rank>.bin`，`local_atomic` 还会读取 `golden_local_atomic_<rank>.bin`。请确认各 rank 都打印 `PASS`。任意一组校验失败时，脚本返回非零状态。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_alltoall_matmul_split_k_urma.hpp` 模板](../../docs/zh/api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.md) · [`ascend950_alltoall_matmul_split_k_urma_local_atomic.h` 模板](../../docs/zh/api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.md)
