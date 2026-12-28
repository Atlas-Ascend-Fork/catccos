# Dispatch + GMM + SwiGLU

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

根据 `expertIdx` 展开并重排本卡 token，按本地专家和来源 rank 分组，使用对应专家的权重执行矩阵乘。将每行结果沿列等分为两半，按 `SiLU(前半) ⊙ 后半` 计算 SwiGLU。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | 先 AllGather 每个专家的 token 计数，再通过 MTE GET 从各来源卡的 SHMEM 读取本卡专家需要的 token。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。`E` 为专家总数，`L = E / RankSize` 为每卡专家数。`M` 是本卡原始 token 数，`topK = 4`。`T` 为本卡专家实际收到的 token 总数，最多为 `4 × RankSize × M`。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | BF16 | 本卡原始 token，按行存储。 |
| `expertIdx` | 输入 | `[M, 4]` | INT32 | 每个 token 对应的全局专家编号。 |
| `B` | 输入 | `[L, K, N]` | BF16 | 本卡各专家的权重，按行存储。 |
| `D` | 输出 | `[T, N / 2]` | BF16 | 本卡专家的激活结果。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 每个 token 有 4 个路由槽位。专家并行度等于 `RankSize`，`E ≥ 4` 且能被 `RankSize` 整除。
- N 为第一段矩阵乘的输出列数，须为偶数。SwiGLU 将列数减半。
- 输出文件按最大行数 `4 × RankSize × M` 分配，只有前 T 行是本卡专家的有效结果。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/dispatch_gmm_swiglu
bash scripts/build.sh
bash scripts/run.sh 0,1 4
```

脚本用法为 `bash scripts/run.sh <device_list> [expert_num]`。脚本按 `device_list` 的长度确定卡数，`FIRST_NPU` 固定为 0，依次使用可见设备 `0 … RankSize - 1`。可选参数 `expert_num` 默认为 4。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

脚本用 [verify_result.py](../utils/verify_result.py) 逐卡比较 `output/output_<rank>.bin` 与 `output/out_swiglu_<rank>.bin`。每项校验均应显示 `PASS`。

## 相关文档

[`alltoallv_gmm_v2.hpp` 模板](../../docs/zh/api/dgemm/kernel/alltoallv_gmm_v2.md) · [算子总览](../../docs/zh/operators.md)
