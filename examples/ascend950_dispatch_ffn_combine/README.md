# Ascend 950 Dispatch + FFN + Combine

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

对每个 token 选择的专家执行两段 MXFP8 分组矩阵乘，中间经过 SwiGLU 和动态量化。各专家的 BF16 结果回到来源卡后，按门控权重合并并恢复输入顺序。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE。Dispatch 通过 GET 收集打包的量化 token 和缩放因子，Combine 通过 MTE 写回来源卡的 SHMEM 接收区。 |

## 样例参数说明

`M` 为每卡 token 数，`K` 为特征宽度，`N` 为第一段 FFN 输出宽度。`RankSize` 为卡数，`T = TOPK`，`L = expert_num / RankSize`。下表采用 PyTorch 入口的张量名称和存储形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | `[M, K]` | BF16 | 本卡输入 token。 |
| `expert_idx` | 输入 | `[M, T]` | INT32 | 每行 T 个互不重复的全局专家编号。 |
| `gate_weight` | 输入 | `[M, T]` | FP32 | 每个路由槽位的合并权重。 |
| `w1` | 输入 | `[L, N, K]` | FP8 E4M3 | 上投影权重，每个本地专家一组。 |
| `w1_scale` | 输入 | `[L, N, K/32]` | FP8 E8M0 | 沿 K 轴每 32 个值一组。 |
| `w2` | 输入 | `[L, K, N/2]` | FP8 E4M3 | 下投影权重，SwiGLU 后的输入宽度为 N/2。 |
| `w2_scale` | 输入 | `[L, K, N/64]` | FP8 E8M0 | 沿 N/2 轴每 32 个值一组。 |
| `y` | 输出 | `[M, K]` | BF16 | 合并后的输出，与输入行顺序一致。 |

`x`、输出 `y` 及路由张量按 `RowMajor`（行主序）连续存储。`w1` 和 `w2` 在 PyTorch 侧保持表中的三维形状，但 Kernel 按每个专家的 `ColumnMajor`（列主序）权重解释。

## 使用约束

- `M`、`K`、`N` 均为正整数，`K` 为 256 的倍数，`N` 为 512 的倍数。
- `expert_num >= TOPK`，且 `expert_num` 能被 rank 数整除。
- `device_id_list` 最多包含 8 张卡。

## 编译运行与验证

按[仓库说明](../../README.md)加载 CANN 环境并准备 CATLASS 与 SHMEM，确认 `3rdparty/shmem/install/set_env.sh` 可用。数据生成依赖 NumPy、SciPy 和支持 `torch.float8_e8m0fnu` 的 PyTorch。能导入 `torch_npu` 时，参考数据生成脚本用首张卡执行路由和反重排，否则在 CPU 上执行这两步。

从仓库根目录构建 `build/bin/ascend950_dispatch_ffn_combine`，用设备 0、1 和 16 个全局专家运行。

```bash
cd examples/ascend950_dispatch_ffn_combine
bash scripts/build.sh
bash scripts/run.sh 0,1 16
```

脚本用法为 `bash scripts/run.sh device_id_list [expert_num]`。`device_id_list` 为逗号分隔的 NPU 编号，`expert_num` 默认为 16。脚本按 [scripts/test_shapes.csv](scripts/test_shapes.csv) 的 `M,K,N` 列逐行生成输入和参考数据，为每张卡启动一个进程。

### 运行参数

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `TOPK` | 每个 token 选择的专家数 | `6` |
| `GMM1_M_TILE` | 第一段分组矩阵乘的 M 方向分块，可选 128 或 256 | `128` |
| `ROUTING_MODE` | 路由分布，可选 `random` 或 `balanced` | `random` |
| `CSV_FILE` | 自定义用例文件 | `scripts/test_shapes.csv` |
| `EXEC_BIN` | 自定义可执行文件路径 | 仓库下的 `build/bin/ascend950_dispatch_ffn_combine` |
| `IPPORT` | SHMEM 初始化地址 | `tcp://127.0.0.1:27008` |
| `OUTPUT_FILE_WAIT_RETRIES` | 等待每卡输出文件大小稳定的最大检查次数，每次间隔 0.1 秒 | `600` |

例如，四卡均衡路由可用下面的命令，将第一段矩阵乘的 M 方向分块改为 256。

```bash
ROUTING_MODE=balanced GMM1_M_TILE=256 bash scripts/run.sh 0,1,2,3 16
```

### 结果验证

脚本在本样例的 `output/` 目录中逐卡比较 `output_<rank>.bin` 和 `out_gather_combine_<rank>.bin`。每个 `verify_<rank>.log` 都应显示 `PASS`。任一进程失败、输出文件未按时写完或校验失败时，`run.sh` 返回非零状态。

## PyTorch eager 接入

在已安装 CANN 和 torch_npu 的环境下，从仓库根目录构建 PyTorch 绑定。

```bash
source examples/utils/setup.sh -soc_type Ascend950
cmake -S . -B build-torch -DCATLASS_BISHENG_ARCH=a5 \
  -DCATCCOS_TORCH_EXTENSION=ON -DCATCCOS_BUILD_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-torch --target catccos_torch -j8
export LD_LIBRARY_PATH="$PWD/build-torch/lib:$LD_LIBRARY_PATH"
```

每个 rank 使用一个进程。在调用前设置 `device_id`、`rank`、`world_size`，准备上表中的输入，并将 `tcp://host:port` 换成所有进程可达的初始化地址。各进程按相同顺序初始化、计算和释放资源。

```python
import torch
import torch_npu

torch.npu.set_device(device_id)
torch.ops.load_library("build-torch/lib/libcatccos_torch.so")
torch.ops.catccos.init(rank, world_size, 2 * 1024**3, "tcp://host:port")
y = torch.ops.catccos.ascend950_dispatch_ffn_combine(x, expert_idx, gate_weight, w1, w1_scale, w2, w2_scale)
torch.ops.catccos.finalize()
```

所有张量须位于 `init` 选定的 NPU，使用连续的 `ACL_FORMAT_ND` 存储。[PyTorch 绑定](../torch_binding/src/torch_bindings.cpp)检查 `M × TOPK × RankSize ≤ INT32_MAX`、UB 和对称区容量。所有 rank 完成计算后协调调用 `finalize`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_alltoall_gmm.hpp` 模板](../../docs/zh/api/dgemm/kernel/ascend950_alltoall_gmm.md) · [`ascend950_gmm_alltoall.hpp` 模板](../../docs/zh/api/dgemm/kernel/ascend950_gmm_alltoall.md)
