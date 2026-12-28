# Dispatch + FFN + Combine

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每个 token 按路由表展开为 4 行。各卡对分到本卡专家的行依次执行分组矩阵乘、SwiGLU 和第二次分组矩阵乘，再将结果送回来源卡，按门控权重合并为原始 M 行。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品、Atlas A3 系列产品 | 先 AllGather 各卡的专家计数。Dispatch 用 MTE GET 从来源卡读取 token，Combine 用 MTE PUT 将第二段矩阵乘的结果写回来源卡。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。`E` 为专家总数，`L = E / RankSize` 为每卡专家数。`M` 是本卡原始 token 数，`topK = 4`。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | BF16 | 原始 token。 |
| `expertIdx` | 输入 | `[M, 4]` | INT32 | 每个 token 对应的全局专家编号。 |
| `B` | 输入 | `[L, K, N]` | BF16 | 第一段分组矩阵乘权重。 |
| `B2` | 输入 | `[L, N / 2, K]` | BF16 | 第二段分组矩阵乘权重。 |
| `probs` | 输入 | `[M, 4]` | FP32 | 按路由槽位排列的门控权重。 |
| `D` | 输出 | `[M, K]` | BF16 | 按原始 token 顺序合并后的结果。 |

## 使用约束

- `M`、`K`、`N` 均为正整数，`run.sh` 在单机最多启动 8 个 rank。
- 每个 token 有 4 个路由槽位。专家并行度等于 `RankSize`，`E ≥ 4` 且能被 `RankSize` 整除。
- N 为第一段矩阵乘的输出列数，须为偶数。SwiGLU 将列数减半。

## 编译运行与验证

按[仓库说明](../../README.md)准备环境，在仓库根目录执行以下命令。

```bash
cd examples/dispatch_ffn_combine
bash scripts/build.sh
bash scripts/run.sh 0,1
```

脚本用法为 `bash scripts/run.sh <device_list> [expert_num]`。`device_list` 的首个编号决定起始卡，列表长度决定卡数。请填写连续设备编号。可选参数 `expert_num` 默认为 4。

在 [test_shapes.csv](scripts/test_shapes.csv) 中按 `M,K,N` 列顺序设置用例。脚本逐行生成输入与参考结果。

### 结果验证

脚本用 [verify_result.py](../utils/verify_result.py) 逐卡比较 `output/output_<rank>.bin` 与 `output/out_gather_combine_<rank>.bin`。每项校验均应显示 `PASS`。

### 四卡和八卡

八卡运行时需显式指定专家数，例如 8 个专家。调整卡数或形状后重新生成数据并检查工作区容量。

```bash
bash scripts/run.sh 0,1,2,3
bash scripts/run.sh 0,1,2,3,4,5,6,7 8
```

### 路由与工作区

[Device 实现](dispatch_ffn_combine_device.h)通过 `WorkspaceInfo` 管理本地内存与对称内存。

- `moe_init_routing_v2` 产生 `expandedRowIdx`、`tokensPerExpert` 和重排后的 `symmetricA`。第一段 GMM 直接读取 `symmetricA`，因此调用时 `gmA` 可传空指针。
- 路由与第一段 GMM 依次复用本地工作区。两次 GMM 与 SwiGLU 通过核间标志同步，Host 的 `GetWorkspaceSize` 需覆盖中间结果与计数表。扩大卡数时按最多 `4 × M × RankSize` 行复核容量。
- 回传结果复用 `symmetricA` 的 `[4 × M, K]` 空间。`MoeTokenUnpermute` 按 `expandedRowIdx` 恢复顺序，对每个 token 的 4 行乘以对应 `probs` 后求和。

若整行结果异常，依次检查 `output/` 中的 `in_routing_matrix_a_<rank>.bin`、`in_routing_expert_idx_<rank>.bin`、两段权重 `in_gmm_matrix_b_<rank>.bin`、`in_gmm_matrix_b2_<rank>.bin` 和 `in_gather_gate_weight_<rank>.bin`，再检查展开索引及回传缓冲区。

若编译环境未生效，按安装位置加载 CANN，再检查 `ASCEND_HOME_PATH`、`LD_LIBRARY_PATH` 和 `PYTHONPATH`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 相关文档

[`alltoallv_gmm_v2.hpp` 模板](../../docs/zh/api/dgemm/kernel/alltoallv_gmm_v2.md) · [`gmm_alltoallv_v2.hpp` 模板](../../docs/zh/api/dgemm/kernel/gmm_alltoallv_v2.md) · [算子总览](../../docs/zh/operators.md)
