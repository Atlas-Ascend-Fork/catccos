# Phase 3 / 4　Ascend C/C++ 路线手册

本手册适用于 **CATCCOS 仓内各类通算融合算子**的 Ascend C/C++ 开发（包括但不限于各类集合通信 + 矩阵乘、动态路由融合、量化融合及后端替换）。

在仓库根目录可用以下命令建立当前版本的样例与内核索引：

```bash
git ls-files 'examples/*/CMakeLists.txt' 'include/catccos/dgemm/kernel/*.hpp'
```

---

## 1. 按“通用融合模式”定位起点样例

先按**计算与通信的先后顺序、路由特征和传输后端**判断所属模式，再到 `examples/` 下找最相近的实现（下表中的算子名仅为仓内示例，不限于这些算子）：

| 通用模式 / 维度 | 代表示例（仅供参考） | 重点核对项 |
|---|---|---|
| **通信先 → 计算** | `examples/ascend950_allgather_matmul/` 等 | 通信侧把数据写入各目的 rank 槽位并发布 `ready`；计算侧消费 workspace 与本地操作数，用完发 `release` |
| **计算先 → 通信** | `examples/ascend950_matmul_reduce_scatter/` 等 | 计算侧先完成本地结果写回并通知；通信侧再按分片发起远端拉取/推送与归约（核对累加类型与输出轴） |
| **通信后端替换** | `examples/ascend950_allgather_matmul_udma/` 与对应 MTE 示例 | 区分本地搬运与跨 rank 提交，核对分核、方向、WQE scratch、完成与 `quiet` 的实际调用，再同步更新 Host transport |
| **变长 / 动态路由融合** | `examples/ascend950_alltoallv_grouped_matmul/`、`dispatch_ffn_combine` 等 | 核对接收计数、前缀和、变长分片、permutation/回程权重与空分组处理 |

---

## 2. 四层通用开发主线

1. **组件层（Config）**：沿 `*_device.h` 确认 `ArchTag`、`MmadDispatchPolicy`、`L1/L0 TileShape`、`TileCopy`、`BlockMmad`、`BlockComm`、`scheduler` 和 workspace stages 的真实类型，并核对当前 `3rdparty/catlass` 和 `3rdparty/shmem` 版本。GEMM 优先复用已有 Cube 矩阵乘路径；标量三重循环和 Host 分步参考仅用于对照，不能代替设备上的通算融合。
2. **Kernel 层**：语义与调度已匹配时直接复用现有模板。确需改流水时，在对应 `include/catccos/` 子目录实现 `Arguments → Params → device` 调用链，核对 layout、分核、`ready/release` 及 workspace 复用。`tile` 视图只描述地址和形状，实际搬运与完成事件必须能追到对应实现。
3. **Example 层**：沿 `main.cpp → *_host.h / *_device.h → device entry` 串起 tiling、参数顺序、分配/释放、SHMEM 初始化、stream 与 launch。检查每个可能失败的初始化返回值，避免把空指针或未就绪堆传给 kernel；确保 CMake 目标、架构宏、`build.sh` SoC、`run.sh`、测试 shape 和数据生成参数一致（尤其留意 CSV 的 `M,K,N` 与 kernel 的 `M,N,K` 顺序）。
4. **批量测试接入（按需）**：以 `tests/dynamic_tiling/README.md` 为入口；从 `utils/info.h` 的枚举与名称映射，追到 `tests/dynamic_tiling/include/operator_host.h`、对应架构与 dtype 的 `impl/kernel_*.cpp`、`include/launch_map.h` 注册；确需查表时再填 LUT。example 与批量框架各自构建并分别验证入口。

---

## 3. 按改动范围查阅手册

| 当前改动范围 | 阅读顺序 | 完成条件 |
|---|---|---|
| 新 dtype、layout 或 ArchTag（复用现有流水） | [配置模板与容量规则](cpp-config.md) → [Example 模板](cpp-example.md) | Host、Config、kernel 看到相同的地址空间、类型、有效 tile 与启动参数 |
| 新通算顺序，或保留 Legacy 并派生 TLA | [Kernel 两种生成模式](cpp-kernel.md) → [配置模板](cpp-config.md) → [Example 模板](cpp-example.md) | `Arguments` 能完整恢复 `Params`；AIC/AIV 每个等待都有匹配的生产者 |
| 替换通信后端（如 MTE → UDMA） | [UDMA 改造清单](cpp-udma.md) → [代码走读](../../catccos-ops-code-review/references/cpp-review.md) | peer offset、WQE scratch、`quiet`、子核分配与 Host transport 由同一版配置驱动 |
| 接批量测试或 PyTorch 框架 | [dynamic_tiling 七步](../../catccos-ops-correctness-eval/references/dynamic-tiling.md) 或 [Torch 完整接入](../../catccos-ops-torch-bind/references/torch-binding.md) | 从新增入口完成构建和多卡验证，并复用相同语义 oracle |

遇到运行时错误时，按 [分层定位表](../../catccos-ops-compile-debug/references/triage.md) 回到最早失败边界排查。

---

### 通算融合的数据面与累加

从所选模式的参考样例出发，沿调用点确认实际实例化的 kernel 文件，按下面 6 个环节逐一实现与自测：

| 环节 | 实现与自测要点 |
|---|---|
| **入口与资源** | Host 解析维度、rank 和设备映射，检查乘积、对齐与容量溢出。先绑设备、初始化流和 SHMEM，逐 rank 同序申请对称区；记录每个失败调用与返回码并按逆序释放已创建资源 |
| **下发参数** | 核对 `Arguments → Params → Block` 的类型、stride 单位、局部/远端指针与有效访问范围。保持 CMake target 级 include/link 选项、架构与依赖版本一致，确认 host 分派覆盖新增 Config |
| **本地计算** | 独立验证单个输出 tile，标明输入 layout、K 尾块、累加 dtype 与 FIX 写回位置。每 rank 的本地贡献只写一次；量化/激活/bias 严格按数学公式放在归约之前或之后 |
| **通信原语** | 从 `include/catccos/comm/tile/` 核对远端方向（如 `tile_remote_copy_shmem_to_local_ub.hpp` 为 MTE GET，`tile_remote_copy_local_ub_to_shmem.hpp` 为 MTE PUT）。列出目的、源、长度、事件号、peer 及非阻塞返回后的完成等待 |
| **同步装配** | 首轮不等尚未发生的释放；稳态区分本核 pipe 事件、同卡跨核 flag 和跨卡可见性；末轮先排空在途操作再释放资源；核对空任务核与零长度分片能否走到匹配的同步点 |
| **测试交付** | 造数与判定放在独立测试端，按 rank 导出结果或明确拼接顺序；脚本须正确传播失败状态，避免硬编码全机路径或隐藏环境状态 |

#### 多来源归约通用时序

对于**多个来源写入同一目标分片**的归约场景（如 `include/catccos/dgemm/kernel/matmul_reduce_scatter_tla.hpp` 示例），按以下原则设计与校验：

1. **生产与发布**：计算侧等本槽可用后写回本地贡献及供远端读取的对称区，受 FIX 事件保护，完整写回后再发完成通知（如 `flagAicFinishStore`）；所有参与 rank 发布完成后通信侧再读。
2. **批量累加优先**：通信侧在有效区间开启 `AscendC::SetAtomicAdd<ElementD>()` 并复用批量 MTE 路径。调度器跳过本地已写贡献，核对每个远端来源**有且仅被消费一次**。
3. **关闭原子模式与排空**：循环结束后等待写回完成（如 `MTE3_S` 的 `SetFlag/WaitFlag`），再调用 `SetAtomicNone()` 恢复普通覆盖模式；跨 rank 完成屏障后再通知下轮同槽生产。
4. **回退与边界场景**：单写者复制无需开启 atomic。若链路或 dtype 不支持批量原子，评估独占目的分块或独立暂存再归约，并记录额外 GM/UB 与同步成本。控制字标量原子与整块数据批量归约必须分开。
5. **必测验证点**：至少覆盖“初值非零 + 仅单源非零”“ADD 后紧跟普通覆盖”“同进程连续两次不同输入”。若改为远端 `PUT` 或替换为 `UDMA`，需重新推导目的端初始化、可见时机与 `quiet` 语义。

---

## 4. 接口边界

先按 [SHMEM 完成语义与归约模式](shmem.md) 核对具体引擎，再回到对应样例验证：

- 沿实例化类型定位 CATCCOS 的 `CommBlock`、`TileRemoteCopy` 及完成协议，核对**声明、实现、调用点**三者一致。
- 底层 SDK 调用留在对应封装内，算子层只承担该特化明确要求的完成操作；禁止依赖 SHMEM 私有全局对象、复制内部结构体或自行推导远端物理地址。
- 保留 mixed kernel 所需的 vector barrier 与参与范围；替换同步 API 前验证其作用域、硬件支持与整组到达条件。

---

## 5. 从模板落盘与交付收尾

| 模板职责 | 本仓落点 | 适配检查 |
|---|---|---|
| CMake、`main` 与 Host 计划 | [Example 模板](cpp-example.md) | 对齐同 SoC 示例的 target、include、编译定义和链接范围；通过构建参数或环境变量传入 SDK 路径 |
| 通信内核 | [SHMEM 数据面](shmem.md) 与 `comm/block`、`comm/tile` | 按起始偏移、剩余量、单槽容量切块；每次推进有效长度，完成后再复用 |
| 混合计算内核 | [核模板](cpp-kernel.md) 与 [配置](cpp-config.md) | 根据通信/计算顺序明确谁先发布（通信先行则通信侧先发，计算先行则计算侧先发）；动态路由类算子同时保留计数、索引与权重 |
| 造数、启动、比对 | [用例生成](../../catccos-ops-testcase-gen/references/case-matrix.md) 与 [批量运行](../../catccos-ops-correctness-eval/references/validation.md) | 定位仓根、检查参数、独立造数、按 rank 启动并逐 PID 收集状态；所有输出齐备才比对，失败须传播退出码 |

**收尾检查**：
- 保留相邻源码的许可头与命名风格；将参数解析、文件读写、资源管理、地址计算和发射逻辑解耦。
- CMake 优先使用 `target_include_directories`、`target_compile_options`、`target_link_libraries`；避免早返回宏跳过资源释放，按创建逆序清理并遵守 SHMEM 集体释放顺序。
- 在干净输出目录完成一次从构建到逐卡比对的演练，确保 README 命令与当前目标一致，移除占位符、临时 dump、硬编码路径和演示数据。
