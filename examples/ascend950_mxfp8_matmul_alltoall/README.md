# Ascend 950 MXFP8 MatMul + AllToAll（切 N 轴）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡对 MXFP8 输入按缩放因子反量化，得到逻辑乘积 `C_i = A_i @ B`，再沿 N 轴均分。令 `w = N/RankSize`，目标卡 j 收集各来源的第 j 个列块，输出满足 `D_j[i*M:(i+1)*M, :] = C_i[:, j*w:(j+1)*w]`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | UDMA GET。各卡直接保留自己的列块，通过 UDMA 从其他来源的对称区读取所需列块。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | MXFP8 E4M3 | 各卡独立的行分片。 |
| `B` | 输入 | `[K, N]` | MXFP8 E4M3 | 各卡使用相同权重，按行存储。 |
| `aScale` | 输入 | `[M, K/32]` | FP8 E8M0 | A 每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `bScale` | 输入 | `[K/32, N]` | FP8 E8M0 | B 每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `D` | 输出 | `[RankSize × M, N/RankSize]` | FP16 | 第 i 段对应来源 i 的 M 行。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，运行脚本在单机最多启动 8 个 rank。
- `run.sh` 跳过 M 或 N 不能被 RankSize 整除的用例。当前 `main.cpp` 选择 `N0=256`，还要求 `N/RankSize` 为 256 的倍数，确保一个矩阵块完全落在同一目标卡的列区间内。
- Host 要求 `AIC 核数 × commInterval` 能被 `RankSize` 整除，本例 `commInterval=3`。
- Host 内存分配要求 `K` 必须为 64 的倍数。相邻两组缩放因子成对存储，`aScale` 和 `bScale` 的存储形状分别为 `[M, K/64, 2]` 和 `[K/64, N, 2]`。

### 切分方向

当前 [模板实例化](ascend950_mxfp8_matmul_alltoall_device.h) 选择 `MatmulAllToAllMxSliceN`，[运行脚本](scripts/run.sh) 使用 [沿 N 轴的参考数据](scripts/gen_data_slice_n.py)。另一个 [沿 M 轴的脚本](scripts/gen_data_slice_m.py) 对比的是将每卡乘积切成 `[M/RankSize, N]` 行块、再拼成 `[M, N]` 的语义。两种结果元素总数相同，排列不同。仅更换参考数据脚本无法切换内核的切分方向。

## 代码组织

```text
ascend950_mxfp8_matmul_alltoall/
├── ascend950_mxfp8_matmul_alltoall_device.h  # Kernel 与通信模板实例化
├── ascend950_mxfp8_matmul_alltoall_host.h    # Host 参数和算子封装
├── main.cpp                                  # 输入、下发和校验
└── scripts/                                  # 构建、运行和参考数据
```

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 Python 依赖。从仓库根目录执行以下命令。

构建脚本会清空仓库根目录的 `build/`，请先保留需要的构建产物。

```bash
cd examples/ascend950_mxfp8_matmul_alltoall
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh device_list`。`device_list` 为逗号分隔的 NPU 编号，上例使用设备 6 和 7。

在 [scripts/test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。

### 结果验证

脚本逐行生成输入和参考结果，启动各 rank 后调用 [verify_result.py](../utils/verify_result.py) 校验。每个 rank 的 `output_<rank>.bin` 都要与对应的 `golden_<rank>.bin` 比较通过。每项校验均应显示 `PASS`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_matmul_alltoall_mx_slice_n.hpp` 模板](../../docs/zh/api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md)
