---
name: catccos-ops-torch-bind
description: 为已有 CATCCOS 算子添加 PyTorch wrapper、runtime 和 Meta 注册，并从框架调用入口完成回归。
---

# Phase 5.5　Torch 接入

**输入**　用户要求的框架 API、已验证的设备实现和 Phase 2 用例。

## 1. 决定接口和张量契约

确认用户需要注册的 `torch.ops.catccos.<op>` 名称、输入输出张量、shape 和 stride、dtype、进程组/rank 参数、返回值与 workspace 所有者。给出一个实际 Python 调用及每 rank 的预期输出 shape。Python CATLASS 已有 Python 启动入口时，复用其设备实现；若用户要求 Torch dispatcher 注册，仍需完成下面的框架契约和回归。

## 2. 参照同仓样例接四个位置

| 从哪里开始 | 要完成的接线 |
|---|---|
| `examples/allgather_matmul/allgather_matmul_wrapper.cpp` | 读设备与当前 stream，校验张量维度、dtype、布局，按已验证的 host ABI 组装参数并发起 launch |
| `examples/torch_binding/include/catccos_torch_kernel.h` | 声明 wrapper，对照实现逐个核对参数顺序、类型、返回值及可选参数 |
| `examples/torch_binding/src/torch_bindings.cpp` | 定义 schema，将同名操作注册到 PrivateUse1/NPU，引到新 wrapper；核对初始化与销毁入口 |
| `examples/torch_binding/src/torch_bindings_meta.cpp` | 给同一 schema 注册 Meta，实现只依赖元数据的 shape/dtype 推导，支持的参数和错误条件与 runtime 对齐 |

再沿 `examples/CMakeLists.txt` 查看 `CATCCOS_TORCH_EXTENSION` 和 `CATCCOS_TORCH_SUPPORTED`，使目标 wrapper 和运行时都进入构建。用当前样例的 `scripts/build_python.sh`、`scripts/run_python.sh` 确认环境、扩展库名、加载顺序和实际运行参数；新算子替换为自己的名称。

## 3. 把设备生命周期接到框架

- 在 rank 已绑定相应 NPU、通信域建立后再分配对称 workspace。所有参与 rank 使用一致的对称分配次序和字节数；每次启动按设计初始化归约输出。
- 沿当前框架 stream 提交，确保资源生命周期覆盖最后一次异步读写。检查设备、连续性和支持布局的前置条件，对不支持的输入给出明确错误。
- MMRS 若输入局部乘积 shape 为 [M,N] 且沿 M 等分，Meta 和 NPU 都应返回 [M/R,N]；示例 Python CATLASS 的通信/输出为 FP32。AGMM 改为按来源拼接行，输出精度按各算子设计确定。

## 4. 从用户调用点验收

1. 加载本轮生成的 `libcatccos_torch.so` 和所需依赖，确认能获取所注册的算子，记录实际 Python/torch/torch_npu 环境。
2. 用 Meta tensor 单独检查输出 shape、dtype 和非法入参。在每个 rank 的真实 NPU 上初始化，再通过注册后的 API 运行 Phase 2 的 rank 特有输入。
3. 同步后逐 rank 比对 golden，至少覆盖一个边界 shape；连续调用两次检查 stream 顺序和缓冲复用。资源在所有用到它的工作完成后释放。
4. 若 native 成功、Torch 失败，从 schema → wrapper → device/stream → Params 顺序核对。只有框架入口成功执行且输出通过，才把框架行记为 PASS。

## 5. 把框架结果交回同一次检视

复用 CATCCOS 已有的初始化、对称区和销毁接口。核实当前 Python、Torch、torch_npu、编译器 C++ ABI 和实际加载的扩展路径。用已注册的 `torch.ops.catccos` 入口连接正常设备实现。Python CATLASS 原生 Python 函数可直接调用时也要区分 Python 交付与 dispatcher 注册这两个目标。

最小双卡或实际最小 rank 组验证通过后，在设计承诺的 rank 数、dtype、布局和非默认流上复测。用错误 device、shape 或 dtype 检查框架前置拒绝。将 `native → Torch 复用的 case_id | 库及加载命令 | Meta | 多卡结果 | 重入 | 日志` 交给终审。优化若改变接口、分片、tiling、缓冲或 stream 依赖，重跑对应框架用例。

**交付与下一步**　交付框架入口、构建命令及回归结果。沿用 Phase 0 的性能范围，要求测量或调优时进入 Phase 6。若范围未确认，回到 Phase 0 补问。优化轮中的 Torch 回归回到该轮。

## 操作手册

- [框架入口和回归要求](references/torch.md)
- [TORCH_LIBRARY、Meta 与 wrapper 模板](references/torch-binding.md)
