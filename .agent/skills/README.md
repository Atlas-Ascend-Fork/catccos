# CATCCOS Agent System

CATCCOS（CANN Templates for Compute-Communication Overlap Subroutines）算子开发 Agent 系统。基于结构化 SKILL 知识库，自动化通算融合算子的需求分析、架构设计、代码生成和测试接入。

从 [`.agent/skills/catccos-ops-dev/SKILL.md`](catccos-ops-dev/SKILL.md) 进入。新算子在第一步选择 **Ascend C/C++** 或 **Python CATLASS（tla_dist）**。两条路线共用算子设计、用例生成和逐 rank 验收流程。

## 仓库架构

```
catccos/
├── include/catccos/
│   ├── dgemm/
│   │   ├── kernel/     # Kernel 模板（算子核心逻辑，索引收录 25 个模板）
│   │   ├── device/     # DeviceDGemm 封装（Host端启动入口）
│   │   └── block/      # Block层计算调度/数据搬运
│   ├── comm/
│   │   ├── block/      # Block层通信模块（remote_copy, scheduler等）
│   │   └── tile/       # Tile层远程搬运
│   ├── epilogue/       # Epilogue块（后处理）
│   └── arch/           # 跨Rank同步
├── .agent/
│   └── skills/         # Agent SKILL 知识库（本目录）
├── examples/           # C++ 算子样例（device.h、host.h、main.cpp、scripts/）
├── python/tla_dist_dsl/ # Python CATLASS、通信原语、编译器与融合算子样例
├── tests/              # 批量测试框架（dynamic_tiling）
└── docs/               # 文档
```

---

## Agent 架构

```mermaid
graph TD
    User[用户需求] --> Orchestrator[🎯 Orchestrator<br>需求分析与任务编排]

    Orchestrator -->|缺必要信息| Ask[AskQuestion 或对话补问]
    Ask -->|收到答复| Orchestrator
    Orchestrator -->|信息完整直接执行| Analyzer[📊 Requirement Analyzer<br>需求分析与模板匹配]
    Analyzer --> Cases[🧪 Testcase Generator<br>用例矩阵与独立 golden]
    Cases -->|复用已有 Kernel| Architect[🏗️ Architecture Designer<br>模板组合与配置设计]
    Cases -->|UDMA 替换| UDMA[🔄 UDMA Backend Converter<br>Put/Get 双模式]
    Cases -->|需要新Kernel| KernelGen[⚡ Kernel Generator<br>Kernel层代码生成]
    KernelGen --> Architect
    Architect --> ExampleGen[📦 Example Scaffolder<br>Device/Host/Main/Scripts]
    Cases -->|Python CATLASS（tla_dist）| DSLGen[🐍 Python CATLASS Code Generator<br>计算、通信与启动入口]
    ExampleGen --> Build["🔧 Compile & Debug<br>编译与调试"]
    DSLGen --> Build
    UDMA --> Build
    Build -->|接入测试| TestInteg[🧪 Test Integrator<br>dynamic_tiling 接入]
    TestInteg --> Check
    Build --> Check[🧪 Correctness Evaluator<br>逐 rank 正确性验证]
    Check --> Verifier[✅ Verifier<br>设计走读与静态检查]
    Verifier -->|PyTorch绑定| TorchBind[🔗 Torch Binding<br>PyTorch集成]
    Verifier -->|性能测量| Perf[📊 Performance Evaluator<br>基线与端到端时延]
    TorchBind -->|性能测量| Perf
    Perf -->|已选调优或触发条件| Optim[⚡ Performance Optimizer<br>优化与回归]
    Optim -->|改动后重新编译| Build
    Verifier -->|无需绑定且无需测量| Deliver[📦 Orchestrator<br>汇总结果与交付]
    TorchBind -->|明确不测性能| Deliver
    Perf -->|仅测量、条件未触发或调优已完成| Deliver

    Analyzer --> KB[(知识库<br>operator_index<br>hardware_specs<br>python-catlass / shmem 手册)]
    Architect --> KB
    KernelGen --> KB
    DSLGen --> KB
    UDMA --> KB
```

### SKILL 目录结构

```
.agent/skills/
├── README.md                                 # 本文件
├── init.sh                                   # 多工具初始化脚本
├── catccos-ops-dev/SKILL.md                  # 编排器：路线选择、调度全链路与交付
├── catccos-ops-design/                       # 算子设计
│   ├── SKILL.md                              # 需求解析 → 模板匹配 → 算子设计
│   └── references/                           # 设计手册与知识库
│       ├── requirements.md                   # 需求分析报告 (YAML) 与语义表达脚本
│       ├── design.md                         # 分片、对称内存、AIC/AIV 流水与同步
│       ├── operator_index.md                 # Kernel 模板与 Example 结构化索引
│       └── hardware_specs.md                 # 硬件参数（存储/带宽/数据类型支持）
├── catccos-ops-testcase-gen/                 # 用例生成
│   ├── SKILL.md                              # 用例矩阵、独立 golden 和 checker
│   └── scripts/mmrs_case.py                  # Matmul + ReduceScatter 数据生成与逐 rank 校验
├── catccos-ops-code-gen/                     # 算子代码生成
│   ├── SKILL.md                              # Ascend C/C++ 或 Python CATLASS（tla_dist）
│   └── references/                           # 按实现路线选择手册
│       ├── ascendc.md                        # Ascend C/C++ 路线与组件选择
│       ├── cpp-config.md                     # Config struct 设计（TLA-first 决策树）
│       ├── cpp-kernel.md                     # 新 Kernel 模板生成（Legacy→TLA / 全新）
│       ├── cpp-example.md                    # 完整 Example 目录生成（含脚本和 gen_data）
│       ├── cpp-udma.md                       # 通信后端 MTE→UDMA 替换（Put/Get 双模式）
│       └── python-catlass.md                            # Python CATLASS 计算、通信原语与 kernel 生成
├── catccos-ops-compile-debug/SKILL.md        # 编译、设备启动与故障定位
├── catccos-ops-correctness-eval/             # 正确性验证
│   ├── SKILL.md                              # 多卡执行、逐 rank 对拍与首错定位
│   └── references/dynamic-tiling.md          # dynamic_tiling 7 步接入
├── catccos-ops-code-review/SKILL.md          # 设计走读与 C++ 静态检查（7 类）
├── catccos-ops-torch-bind/SKILL.md           # PyTorch wrapper、运行时与 Meta 注册
├── catccos-ops-performance-eval/             # 性能基线采集
│   ├── SKILL.md                              # 等价基线和端到端时延测量
│   └── scripts/compare_latency.py            # 多卡时延与加速比统计
└── catccos-ops-performance-optim/SKILL.md    # 性能优化迭代与回归
```

### SubAgent 职责与执行顺序

同一阶段可以承担多个职责。下表的顺序对应 Phase 编号，Phase 3 根据已选路线和模板匹配结果执行相应步骤。各阶段的 `SKILL.md` 给出执行流程，`references/` 存放手册，`scripts/` 存放配套工具。

| 顺序 | SubAgent | SKILL | 输入 | 输出 |
|------|----------|-------|------|------|
| 0 | Orchestrator | [`catccos-ops-dev/`](catccos-ops-dev/SKILL.md) | 用户自然语言 | Ascend C/C++ 或 Python CATLASS（tla_dist）、目标设备与交付范围 |
| 1 | Requirement Analyzer | [`catccos-ops-design/`](catccos-ops-design/SKILL.md) | 用户需求、[模板索引](catccos-ops-design/references/operator_index.md) | [需求分析报告 (YAML)](catccos-ops-design/references/requirements.md)、语义脚本、`design.md` |
| 2 | Testcase Generator | [`catccos-ops-testcase-gen/`](catccos-ops-testcase-gen/SKILL.md) | 逐 rank 语义、shape 和精度约束 | 用例矩阵、测试输入、独立 golden 和 checker |
| 3 | Kernel Generator | [`catccos-ops-code-gen/`](catccos-ops-code-gen/SKILL.md) | 需求分析报告、算子设计 | [`kernel.hpp`](catccos-ops-code-gen/references/cpp-kernel.md)（仅需新 Kernel 时） |
| 3 | Architecture Designer | [`catccos-ops-code-gen/`](catccos-ops-code-gen/SKILL.md) | 需求分析报告、Kernel 模板 | [`_device.h`](catccos-ops-code-gen/references/cpp-config.md)（Config 与 tiling） |
| 3 | Example Scaffolder | [`catccos-ops-code-gen/`](catccos-ops-code-gen/SKILL.md) | `_device.h` | [完整 Example 目录](catccos-ops-code-gen/references/cpp-example.md)（Host、Main、CMake、脚本） |
| 3 | UDMA Backend Converter | [`catccos-ops-code-gen/`](catccos-ops-code-gen/SKILL.md) | 已有算子 | [UDMA 版 Kernel + Example](catccos-ops-code-gen/references/cpp-udma.md)（按需） |
| 3 | Python CATLASS Code Generator | [`catccos-ops-code-gen/`](catccos-ops-code-gen/SKILL.md) | 算子设计、设备支持的通信原语 | [Python kernel 与启动入口](catccos-ops-code-gen/references/python-catlass.md) |
| 4a | Compile & Debug | [`catccos-ops-compile-debug/`](catccos-ops-compile-debug/SKILL.md) | 源码、构建脚本与目标 SoC | 可运行产物、复现命令或首个失败点 |
| 4b | Test Integrator | [`catccos-ops-correctness-eval/`](catccos-ops-correctness-eval/SKILL.md) | Example | [dynamic_tiling 接入代码](catccos-ops-correctness-eval/references/dynamic-tiling.md)（按需） |
| 4b | Correctness Evaluator | [`catccos-ops-correctness-eval/`](catccos-ops-correctness-eval/SKILL.md) | 可运行产物、用例与 golden | [逐 rank 验证报告](catccos-ops-correctness-eval/references/validation.md)、误差与首错坐标 |
| 5 | Verifier | [`catccos-ops-code-review/`](catccos-ops-code-review/SKILL.md) | 算子设计、所有生成文件及运行结果 | [静态检查报告](catccos-ops-code-review/references/cpp-review.md)与设计一致性结论 |
| 5.5 | Torch Binding | [`catccos-ops-torch-bind/`](catccos-ops-torch-bind/SKILL.md) | 已验证的 Example | [PyTorch wrapper](catccos-ops-torch-bind/references/torch-binding.md)、Meta 注册与框架回归（按需） |
| 6 | Performance Evaluator | [`catccos-ops-performance-eval/`](catccos-ops-performance-eval/SKILL.md) | 已验证的实现、等价基线和目标 shape | [端到端时延、原始样本与加速比](catccos-ops-performance-eval/references/measurement.md) · [msprof 采集与解析](catccos-ops-performance-eval/references/profiling.md)（按需） |
| 6.5 | Performance Optimizer | [`catccos-ops-performance-optim/`](catccos-ops-performance-optim/SKILL.md) | 性能基线与优化目标 | [逐轮改动、正确性回归和性能复测](catccos-ops-performance-optim/references/optimization.md)（按需） |
| 7 | Orchestrator | [`catccos-ops-dev/`](catccos-ops-dev/SKILL.md) | 各阶段产物 | 最终版本、复现命令、验证结果和未覆盖项 |

---

## 核心设计原则

下文的 TLA-first 策略和 Config 决策流程适用于 Ascend C/C++ 路线。Python CATLASS（tla_dist） 的生成步骤见下方“算子开发标准流程”。

### TLA-first 策略

> **优先使用 TLA API**，实现单一 Kernel 模板跨架构复用。

- **新算子**：直接使用 TLA API（`tla::Shape`, `BlockMmadTla`, `MmadPingpong<ArchTag>`）
- **已有 Legacy Kernel**：不修改原 Kernel，参考其逻辑新建 TLA 版本并行共存
- **已有 TLA Kernel**：直接复用，仅新建 Config 切换 ArchTag

**实证**：`grouped_matmul_alltoallv_tla` (AtlasA2) 和 `ascend950_grouped_matmul_alltoallv` (Ascend950) 共享同一个 Kernel 模板 `GroupedMatmulAllToAllVTla`，仅 Config 中的 `ArchTag` 和 `MmadDispatchPolicy` 不同。

#### TLA vs Legacy API 对照

| 维度 | TLA API（推荐） | Legacy API（存量兼容） |
|------|-------------|------------------|
| TileShape | `tla::Shape<tla::Int<M>, tla::Int<N>, tla::Int<K>>` | `Catlass::GemmShape<M, N, K>` |
| BlockMmad | `BlockMmadTla<Policy, L1, L0, EA, EB, EC, void, TileCopy>` | `BlockMmad<Policy, L1, L0, AType, BType, CType>` |
| DispatchPolicy | `MmadPingpong<ArchTag, enableUnitFlag, ...>` | `MmadAtlasA2Pingpong<enableUnitFlag>` |
| TileCopy | `PackedTileCopyTla<ArchTag, EA, LA, EB, LB, EC, LC>` | 不需要 |

> **Legacy Kernel 不进行迁移或删除**。已有用户可能直接使用了模板库的 Legacy Kernel 实现，必须保持向后兼容。新建的 TLA Kernel 与 Legacy Kernel 并行共存。

### 跨架构 Config 差异

AtlasA2 和 Ascend950 共享同一 TLA Kernel，仅 Config 不同：

```cpp
// === AtlasA2 Config（简洁） ===
using ArchTag = Catlass::Arch::AtlasA2;
using MmadDispatchPolicy = Catlass::Gemm::MmadPingpong<ArchTag, true>;

// === Ascend950 Config（需显式 buffer stage 参数） ===
using ArchTag = Catlass::Arch::Ascend950;
using MmadDispatchPolicy = Catlass::Gemm::MmadPingpong<
    ArchTag, true, false, 1, false, 2, 2, 2, 2>;
```

### 决策流程

```mermaid
graph TD
    Start[新算子需求] --> TLA{"TLA Kernel已存在?"}

    TLA -->|是| REUSE["复用已有TLA Kernel<br>仅切换ArchTag"]
    TLA -->|否| LEGACY{"Legacy Kernel已存在?"}

    LEGACY -->|是| NEWREF["参考Legacy实现<br>新建TLA Kernel<br>（Legacy保持不变）"]
    LEGACY -->|否| NEW["新建 TLA Kernel"]

    REUSE --> CONFIG[生成 Config + Example]
    NEWREF --> CONFIG
    NEW --> CONFIG
```

---

## 算子开发标准流程

基于 CATCCOS 开发一个新的通算融合算子时，先确定每个 rank 的输入、输出、分片和同步时序，再按相同语义准备测试数据与 golden。

**Ascend C/C++**

1. **Kernel层**：选择已有 Kernel 或在 `include/catccos/dgemm/kernel/` 下新建
2. **Device层配置**：在 `examples/<op>/<op>_device.h` 中用 Config struct 组装模板参数
3. **Host层逻辑**：在 `examples/<op>/<op>_host.h` 中实现内存分配/结果回收
4. **Main入口**：在 `examples/<op>/main.cpp` 中构造 Arguments → Initialize → Run
5. **构建脚本**：`scripts/build.sh`, `scripts/run.sh`, `test_shapes.csv`
6. **（可选）测试接入**：修改 `info.h` + `operator_host.h` + Launch 函数 + `launch_map.h`
7. **（可选）PyTorch绑定**：wrapper + torch_bindings + Meta kernel

**Python CATLASS（tla_dist）**

1. **样例选择**　从 `python/tla_dist_dsl/examples/fusion_ops/` 选取相同计算与通信顺序的样例，检查目标 SoC 对通信方式、dtype 和布局的支持。
2. **计算与通信**　以 `matmul_reduce_scatter.py` 为例，`block_mmad` 计算本地乘积，`block_comm` 从其他 rank 读取本卡负责的分片并累加。[Python CATLASS 生成手册](catccos-ops-code-gen/references/python-catlass.md)
3. **编译与启动**　用 `@tla.kernel` 组织 Cube 和 Vector 两部分，分别检查前端 IR、设备编译与多卡运行结果。[Python CATLASS 编译与启动](catccos-ops-compile-debug/references/python-catlass-build.md)

新任务先按 [Phase 0](catccos-ops-dev/SKILL.md) 检查缺项。信息完整直接执行，否则用 AskQuestion 补问并等待回答。没有提问工具时在对话中提问。两条路线都先对拍和检视。未说明是否测性能、是否调优时不能默认跳过。明确要求调优时，先在 Phase 6 记录开箱性能，再进入 Phase 6.5 默认执行 5 轮，最终按相同场景复测精度和性能。

### Example 目录结构标准

```
examples/<op_name>/
├── CMakeLists.txt                # catccos_example_add_executable 宏
├── README.md                     # 使用说明
├── <op_name>_device.h            # Config struct + 预定义 tiling 配置
├── <op_name>_host.h              # 继承 CatccosOperator
├── main.cpp                      # 入口
└── scripts/
    ├── build.sh                  # 编译脚本
    ├── run.sh                    # 运行脚本（gen_data → 多rank启动 → verify）
    ├── test_shapes.csv           # 测试形状（M,K,N）
    └── gen_data.py               # 数据生成（仅全新算子需要）
```

---

## 通信模式速查

| 通信模式 | 默认 CopyDirect | 计算/通信顺序 | 典型 Scheduler | 需要 AtomicAdd |
|----------|----------------|---------------|----------------|----------------|
| AllGather | Put | 通信先 → 计算 | `BlockCommSwizzle` | No |
| ReduceScatter | Get | 计算先 → 通信 | `BlockCommSchedulerReduceScatter` | Yes |
| AllReduce | Get | 计算先 → 通信 | `BlockCommSwizzle` | Yes |
| AllToAllV (MoE) | Get | 计算先 → 通信 | `BlockCommSchedulerReduceScatterAllToAllV` | No |
| AllToAll | Put | 视方向而定 | `BlockCommSwizzle` | No |

> **CopyDirect 默认规则（由计算/通信顺序决定）**：
> - **通信先 → Put**：本地数据 put 到 shmem → shmem 通信结果直接用于计算 → 结果放在 local GM
> - **计算先 → Get**：本地计算后结果放到 shmem → 从远端 shmem get 数据到本地 local GM
>
> CopyDirect 与通信模式完全解耦，用户可显式覆盖。如 AllGather 可用 Get（`allgather_matmul_remote_read`）、ReduceScatter 可用 Put（`matmul_dequant_reduce_scatter_v2`）。

## 架构参数速查

| 参数 | AtlasA2 | Ascend950 |
|------|---------|-----------|
| ArchTag | `Catlass::Arch::AtlasA2` | `Catlass::Arch::Ascend950` |
| CATLASS_ARCH | `2201` | `3510` |
| 模板库支持 | Legacy + TLA | TLA only |
| L0C 大小 | 128K | 256K |
| 核数 | 24AIC + 48AIV | 32AIC + 64AIV |
| FP8 支持 | ❌ | ✅ |
| MXFP8/MXFP4 | ❌ | ✅ |

详细参数见 [hardware_specs.md](catccos-ops-design/references/hardware_specs.md)。

---

## 使用示例

### 场景 1: 标准算子（复用已有 Kernel）

```
用户: "我需要一个 Ascend950 的 MatmulReduceScatter 算子，FP16"
```

先问实现路线、交付范围和其他必要缺项。若选择 Ascend C 并要求调优，默认执行以下流程。

执行链：`Requirement Analyzer → Testcase Generator → Architecture Designer → Example Scaffolder → Compile & Debug → Correctness Evaluator → Verifier → Performance Evaluator → Performance Optimizer（默认 5 轮）→ 最终复测与交付`

### 场景 2: Legacy → TLA 升级

```
用户: "把 matmul_allreduce 改成 TLA 版本"
```

执行链：`Requirement Analyzer → Testcase Generator → Kernel Generator → Architecture Designer → Example Scaffolder → Compile & Debug → Correctness Evaluator → Verifier`

### 场景 3: 全链路

```
用户: "全新的 MoE 融合算子，支持全架构，接入测试，提供 PyTorch 绑定"
```

先确认缺少的算子语义、路线、目标环境和交付范围。若要求完整开发和调优，按下列流程执行。

执行链：`Requirement Analyzer → Testcase Generator → Kernel Generator → Architecture Designer → Example Scaffolder → Compile & Debug → Test Integrator → Correctness Evaluator → Verifier → Torch Binding → Performance Evaluator → Performance Optimizer → Torch 回归与最终交付`

### 场景 4: 通信后端 UDMA 替换

```
用户: "把 ascend950_matmul_reduce_scatter 的通信后端换成 UDMA"
```

执行链：`UDMA Backend Converter → Compile & Debug → Correctness Evaluator → Verifier`（按 Put/Get 模式生成新 Kernel + Example，复用原算子输入与 golden）。[UDMA 改造手册](catccos-ops-code-gen/references/cpp-udma.md)

---

## 安装与配置

通过 `init.sh` 脚本将 CATCCOS Agent 技能安装到不同的 AI 编程工具中。

### 快速开始

```bash
# 在仓库根目录下运行
bash .agent/skills/init.sh
```

默认以 **project 级别** 安装到 **Gemini CLI**。

### 支持的工具

| 工具 | 配置目录 | 配置文件 | 安装命令 |
|------|---------|---------|---------|
| Gemini CLI | `.gemini/skills/` | `GEMINI.md` | `bash .agent/skills/init.sh project gemini` |
| Claude Code | `.claude/skills/` | `CLAUDE.md` | `bash .agent/skills/init.sh project claude` |
| Cursor | `.cursor/skills/` | `.cursorrules` | `bash .agent/skills/init.sh project cursor` |
| Trae | `.trae/skills/` | `AGENTS.md` | `bash .agent/skills/init.sh project trae` |
| GitHub Copilot | `.github/skills/` | `AGENTS.md` | `bash .agent/skills/init.sh project copilot` |

### 安装级别

```bash
# Project 级别（默认）：安装到当前项目
bash .agent/skills/init.sh project gemini

# Global 级别：安装到用户主目录
bash .agent/skills/init.sh global claude

# 指定安装路径
bash .agent/skills/init.sh project gemini /path/to/target/project
```

### 安装原理

`init.sh` 执行 3 个步骤：

1. **链接技能** — 为每个 SKILL 创建 symlink 到工具的配置目录
2. **生成配置** — 创建工具专属的系统提示文件，指向统一入口、阶段索引和知识库
3. **健康检查** — 验证 symlink 完整性，生成 `catccos-manifest.json`

```
安装后目录结构示例（Gemini CLI）：

<project>/
├── .gemini/
│   ├── skills/
│   │   ├── catccos-ops-dev/    → .agent/skills/catccos-ops-dev/
│   │   ├── catccos-ops-design/ → .agent/skills/catccos-ops-design/
│   │   ├── ...                → (symlinks to .agent/skills/*)
│   │   └── README.md           → .agent/skills/README.md
│   └── catccos-manifest.json
├── GEMINI.md                  # 系统提示（自动生成）
└── .agent/
    └── skills/                # 技能源文件（本目录）
```

> 技能通过 symlink 安装，修改 `.agent/skills/` 下的源文件会立即生效，无需重新安装。

### 卸载

删除工具配置目录下的 symlink 和配置文件即可：

```bash
# 示例：卸载 Gemini CLI 配置
for src in .agent/skills/catccos-ops-* .agent/skills/README.md; do
    link=".gemini/skills/$(basename "$src")"
    if [ -L "$link" ] && [ "$(readlink "$link")" = "$(realpath "$src")" ]; then unlink "$link"; fi
done
# 确认 GEMINI.md 是本次安装生成的配置后，移除它并按需恢复原配置备份
rm GEMINI.md .gemini/catccos-manifest.json
```
