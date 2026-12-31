---
name: catccos-ops-compile-debug
description: 编译和调试已有的 CATCCOS Ascend C 或 Python CATLASS（tla_dist） 算子，定位前端、设备编译、链接、初始化、启动或同步故障。
---

# Phase 4a　编译与故障定位

**输入**　Phase 3 的源码、构建入口、目标 SoC，以及失败命令和原始日志（如有）。

## 1. 固定可复现的现场

在用户指定的仓库、容器和环境执行。记录 checkout、固定子模块、Python/编译器、CANN 和 SHMEM 路径、目标 SoC、可用设备、进程数与最小重现命令。在仓根可先执行：

```bash
git rev-parse HEAD
git submodule status 3rdparty/catlass 3rdparty/shmem
command -v python cmake
npu-smi info
```

把构建、各 rank 的 stdout/stderr 分开保存，先按时间找第一个失败的层次。换 SoC、编译器或设备依赖后，使用匹配配置的构建目录，并检查实际加载的库。

## 2. 按路线分层执行

**Ascend C/C++。** 以下是仓内 950 MMRS 的构建和启动入口。运行前核对脚本采用的 SoC、设备列表以及 example 需要的环境。新算子替换成自己的目标。

```bash
cd examples/ascend950_matmul_reduce_scatter
bash scripts/build.sh
bash scripts/run.sh 0,1
```

先看设备模板的首个实例化错误，再确认实际链接的 SHMEM/CANN 库。例如 Python 扩展报 `Python.h` 找不到，先用当前 Python 的 `sysconfig.get_path("include")` 定位头文件，检查失败编译命令的 `-I` 与解释器是否匹配。链接阶段未定义符号时，核对声明来源、链接行及运行时库版本。构建通过后记录本轮产物路径和二进制的架构。

**Python CATLASS。** 从仓根另起 shell 进入 Python CATLASS 目录。分别检查 import、前端 IR、设备 lowering/编译和多进程启动。

```bash
cd python/tla_dist_dsl
python -c 'from catlass._mlir import ir; from catccos import tla_dist'
python examples/fusion_ops/matmul_reduce_scatter.py --dump-tlair
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 examples/fusion_ops/matmul_reduce_scatter.py --force-recompile
```

若第一步失败，按本 checkout 的 Python CATLASS README 核对 Python、pinned Catlass 的 native bridge 和动态库路径。若 IR 生成成功但 lowering 拒绝，记录具体 pass、transport/dtype/stride 和首个诊断。保留 IR 与命令，回到 code-gen 查看能力匹配。真机结果要单独记录。

## 3. 根据首个失败点缩小范围

| 现象 | 先收集的事实 | 下一次复现 |
|---|---|---|
| SHMEM 初始化报错，随后出现 `Memory Heap Not Initialized` | 各 rank 首条 init 诊断、进程数、rank→device 映射、bootstrap 地址、配置的引擎、实际运行库及其返回值说明 | 用相同环境跑匹配的最小初始化/原样例。先解决 init，再重新看分配结果 |
| 只在多卡挂住 | 各 rank 最后到达的轮、slot、peer、flag/barrier，与其他参与者的到达次数 | 用超时包住本次进程，减到能复现的 rank 和轮数。检查无任务参与者是否错过集合屏障 |
| 首轮成功，第三轮或尾段失败 | 上轮释放条件、实际行数、对称区偏移、越界值 | 固定两槽跑三段，对比整 tile 和尾 tile |
| 启动返回成功，输出有错 | 设备同步返回值、每个 rank 退出码、实际输出大小、是否来自本轮 | 保留输入和结果交给 correctness-eval，用独立 golden 找首错坐标 |

例如 `207000` 与 heap 错误连续出现时，保留 `aclshmemi_sync_init` 之前最早的错误并核对本版本错误码与库配置；仅凭后面的 heap 消息不能断定应该增大 heap。修复后重跑原命令，记下最小修复、环境或源码差异、所有 rank 的状态和本次产物。

## 4. 冒烟验证（smoke）通过并可复现后，再交给全量验证

不要光看“编译通过”就直接进入 Phase 4b 全量测试。交接前必须先完成一次**正式、干净、别人照着命令就能复现**的最小冒烟测试：

1. **跑通最小闭环**：用最小支持的卡数（如 2 卡）完整走通 `环境加载 → SHMEM 初始化 → 对称内存分配 → 单次启动 → 等待完成 → 导出结果 → 释放资源`。
2. **修复后去掉临时调试代码再复测**：排错时临时加的 `printf` / `dump` / 调试日志或额外同步，在修完问题后必须关掉，用**正式构建入口**重跑一次原本失败的配置，避免“开着调试碰巧通过”。
3. **留下可复现记录**：按 [分层调试](references/triage.md#从初始化到排空逐段取证) 记下本次代码版本与构建参数、产物路径、动态库来源、设备映射、端口/UID、启动命令、超时与各 rank 退出码（若失败则保留最早报错和首个失败 rank）。

> **阶段边界**：冒烟通过只代表“链路通了”，不等于算子完全正确；全量用例矩阵仍由 Phase 4b（`correctness-eval`）负责。

**交付与下一步**：可运行的二进制或 Python CATLASS 设备产物 + 可复现的冒烟命令 → 交给 `correctness-eval`。若受环境或后端能力阻塞，则写明首个诊断、支持边界和受影响的阶段。

## 操作手册

- [Ascend C 构建与启动诊断](references/ascendc-build.md)
- [Python CATLASS 的 IR、设备编译和启动](references/python-catlass-build.md)
- [按失败现象定位](references/triage.md)
