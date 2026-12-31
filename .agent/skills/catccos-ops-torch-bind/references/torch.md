# Phase 5.5　可选的 PyTorch 接入

先确定用户需要的接口（Python 可调用 kernel，或注册到 `torch.ops.catccos` 的框架算子）。Python CATLASS 示例可被 Python 调用；要求 Torch 注册时另验框架 ABI 和调度。

C++ 接入可从 `examples/allgather_matmul/allgather_matmul_wrapper.cpp` 追到 `examples/torch_binding/include/catccos_torch_kernel.h`、`examples/torch_binding/src/torch_bindings.cpp` 和 `examples/torch_binding/src/torch_bindings_meta.cpp`。沿 `examples/CMakeLists.txt` 的 Torch 开关与支持列表接入 kernel 动态库；对齐 wrapper、声明及调用三方签名。运行时与 Meta 注册使用相同的参数顺序、输出 shape、dtype 和 rank 分片。复用框架当前 device/stream，与已有初始化/销毁约定一致。

从目标 `torch.ops.catccos` 或约定的 Python API 实际启动，覆盖约定的 rank 和至少一个边界 shape；用 Phase 2 的独立参考对每个输出验值，检查异常输入。若优化改了签名、分块或 workspace，重新构建受影响的扩展并重跑框架用例，分别记录 native 和 Torch 结果。

完整的 wrapper 声明/定义、CMake 开关、TORCH_LIBRARY 与 Meta 注册、Python 脚本及核对清单见 [Torch 接入模板](torch-binding.md)。先核对 native example 的 Arguments 和内存生命周期，再把同一 case 从注册后的 `torch.ops.catccos` 入口运行。

### 复用本仓的运行时状态

沿 [torch_bindings.cpp](../../../../examples/torch_binding/src/torch_bindings.cpp) 的 get_catccos_state、init、get_catccos_symm_ptr 和 finalize 查资源归属。新增算子共用同一个注册库和生命周期，避免每个 wrapper 复制一个 Manager。调用前核对 rank_id、rank_size、local_mem_size 与 ip_port，测试未初始化、相同配置重复初始化、不同 rank 配置冲突。有效输入的所有 rank 以同一顺序完成初始化、调用、同步和退出。

当前 get_catccos_symm_ptr 首次按请求量分配并清零，随后复用时检查 `state.symmBytes >= bytes`。后续请求更大时会拒绝，不能假设自动扩容或自动清零。用“大→小→大”和“小→大”各跑一次。前者检查旧值污染，后者按接口契约验明确拒绝或预先规划全组最大容量。若交付要求同进程动态扩容，需另行设计所有 rank 排空和重新分配的时机。验证最后一次消费完成后由拥有者调用 finalize。

### 框架侧的独立验收

沿本仓共用的 examples/torch_binding 注册，先确认目标已列入当前 SoC 的构建列表。用本次构建的动态库和实际 Python 解释器加载，记录模块路径与依赖解析，避免旧安装同名覆盖。记录本仓实际生成的库名和加载目录。

| 实验 | 需要观察的结果 |
|---|---|
| schema 与 Meta | 以相同参数分别跑形状推导和设备分派，核对 tuple 顺序、分片、dtype 和可选参数。Meta 不触发设备通信 |
| 设备与 stream | 在非默认流先产生输入，随后调用算子并消费输出。用明确事件与检查流汇合，排查隐式切流、过早释放和全局同步掩盖的问题 |
| 生命周期 | 同进程连续调用两次，改变 seed，再切换 shape。检查缓存键、临时区容量、对称分配顺序和进程组状态。库不释放调用方资源 |
| 异常 | 所有 rank 一致提供不支持的布局、dtype 或分片。应在集合通信前明确拒绝。若接口允许 contiguous 转换，记录复制开销 |
| 三方对拍 | native、框架、独立 golden 使用相同的量化后输入。两条实现分别对 golden 验证，另核对包装前后是否转置、丢失输出或换了归约类型 |

主场景若是 Torch 调用，正式时延覆盖该入口的必要转换和等待。框架支持、图模式支持与 native 正确性分行报告，只声明已验证的范围。
