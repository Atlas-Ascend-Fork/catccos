# PyTorch 扩展

[English](README_en.md)

打开 `CATCCOS_TORCH_EXTENSION` 后，[构建配置](../CMakeLists.txt)按目标架构选择一个算子，与公共的 `init`、`finalize` 一起注册到 `torch.ops.catccos`。

| 支持机型 | 算子入口 | 输入与输出 | 样例 |
| --- | --- | --- | --- |
| Atlas A2 / A3 | `allgather_matmul(a, b, rank_size)` | 同卡 FP16 输入 `[M, K]`、`[K, N]`，输出 `[rank_size × M, N]` | [AllGather + MatMul](../allgather_matmul/README.md) |
| Ascend 950PR&950DT 系列产品 | `ascend950_dispatch_ffn_combine(x, expert_idx, gate_weight, w1, w1_scale, w2, w2_scale)` | BF16 token、路由参数和 MXFP8 权重，输出与 x 同形的 BF16 矩阵 | [Dispatch + FFN + Combine](../ascend950_dispatch_ffn_combine/README.md) |

## 编译与调用

准备配套的 CANN、PyTorch 和 `torch_npu`。Atlas A2 / A3 用户可从仓库根目录运行双卡测试。

```bash
cd examples/allgather_matmul
bash scripts/build_python.sh
ASCEND_RT_VISIBLE_DEVICES=0,1 bash scripts/run_python.sh 0,1
```

[运行脚本](../allgather_matmul/scripts/run_python.sh)根据列表长度启动进程，[Python 样例](../allgather_matmul/scripts/allgather_matmul.py)按 rank 选择可见设备。rank 0 写出结果，脚本逐组校验。确认每项显示 `PASS` 且汇总中 `fail=0`。

Ascend 950 用户按[样例中的 PyTorch eager 接入说明](../ascend950_dispatch_ffn_combine/README.md#pytorch-eager-接入)构建 `catccos_torch`，使用 `-DCATLASS_BISHENG_ARCH=a5`。输入张量须在同一张 NPU 上，连续存储并采用 `ACL_FORMAT_ND`。

两个架构的注册算子在编译期二选一互斥：使用 `-DCATLASS_BISHENG_ARCH=a5` 选择 Ascend 950 实现，否则保留 Atlas A2/A3 实现。

对于 `ascend950_dispatch_ffn_combine`，要求 `K % 256 == 0`、`N % 512 == 0`，且 `init()` 选择的 NPU 必须与所有输入张量所在设备一致。

每个 rank 对应一个进程。先选择设备并用 `torch.ops.load_library` 加载构建目录下的 `lib/libcatccos_torch.so`，再依次调用 `torch.ops.catccos.init(rank_id, rank_size, local_mem_size, ip_port)`、对应算子和 `torch.ops.catccos.finalize()`。各进程使用相同的总卡数和通信地址，`local_mem_size` 以字节为单位。

[算子总览](../../docs/zh/operators.md) · [扩展构建](CMakeLists.txt) · [接口注册](src/torch_bindings.cpp) · [Meta 形状推导](src/torch_bindings_meta.cpp)
