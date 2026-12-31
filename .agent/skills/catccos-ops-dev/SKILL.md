---
name: catccos-ops-dev
description: 在 CATCCOS 仓内设计、生成、调试和验证 Ascend C/C++ 或 Python CATLASS（tla_dist） 通算融合算子，支持逐 rank 正确性、Torch 接入、性能基线和优化。适用于新算子、已有融合 kernel 的适配或开发流程中的指定阶段。
---

# CATCCOS 通算融合算子开发

### Phase 0　路线与交付范围

**第一步先判断信息是否完整。完整就直接执行，缺少影响当前任务的决定就调用 AskQuestion，等待用户回答。** 不要对已明确的选项二次确认。新算子开发未明确交付终点时，禁止自行填 `false`、跳过 Phase 6 或在精度通过后宣布完整开发结束。

1. **提取已有信息。** 从本次请求、已确认的上下文及用户允许读取的文件中填写 `phase0_intake`。先记录任务开始时间。只在授权环境内探测可确定的技术信息，不用环境默认值猜测用户的交付意图。
2. **按任务检查缺项。** 新算子需明确实现路线、算子名、语义或可用 Golden、dtype、目标平台和交付终点。用现有实现修复时可沿用其路线。输入输出、布局、分片和 rank 数能由接口或 Golden 确定时不再问。只有跨卡任务才需要通信组信息。只做设计、查错、检视或单阶段任务时只检查该范围的必要信息。
3. **核对执行条件。** 需要真机时确定本地或远程环境。远程按需确认主机、容器、工作目录、环境加载方式。用户限定容器时连探测、同步落盘、编译和测试都在容器内完成，宿主机只作进入容器的通道。遵守参考目录、单 kernel、shape 泛化等约束。若指定的 Python CATLASS 或后端缺能力，报告具体缺口，不能擅自替换。
4. **确定性能范围。** 按下表取值。需要性能时记录全部目标 shape 和计时口径。允许助手选型时可采用代表性 S/L 用例。用户要求指定生产场景却未给出或无法定位时需补问。明确调优但未指定阈值或轮数时，以首次精度通过版为比较起点，默认 5 轮，无需追问阈值。

| 用户意图 | `performance_required` | `performance_auto_optim` | `optim_mode` 与后续阶段 |
|---|---|---|---|
| 仅设计、只做精度、明确不做性能 | false | false | `off`，到约定终点 |
| 只测性能、只采基线、不做调优但要测时延 | true | false | `off`，执行 6 |
| 开发并调优、自动优化、要求优化前后对比 | true | true | `rounds`，执行 6 → 6.5，即使开箱已达标 |
| 明确要求未达标才调优 | true | true | `if_unmet`，执行 6 后按已约定指标判断，条件不明先问 |
| 仅说开发、未说明做到哪一步，或说要测性能但优化意图不明 | 未知项保留 `null` | 未知项保留 `null` | `pending`，先问缺项，不得跳过 |

**提问协议。** 一次合并缺项，按路线、验收范围、输入与环境的顺序，仅展示缺失或冲突的问题。优先调用客户端 `AskQuestion` 或等价交互工具。若模型或客户端没有此工具，直接在对话中列出同样的问题并结束当前回复。未收到答案前不得开始依赖该决定的阶段。超时、预选值、工具不可用或答复不完整都不代表同意。收到答复后合并原需求，仅追问剩余缺项。

- 路线未知时问“本次用 Ascend C/C++ 还是 Python CATLASS（tla_dist）？”
- 交付范围未知时问“本次开发做到哪一步？① 精度验证、性能测量和自动调优（默认 5 轮） ② 精度验证和性能测量 ③ 只做精度验证 ④ 只出设计”。已知要测性能时只问“测完性能后是否继续自动调优（默认 5 轮）？”
- 数值、环境或约束冲突时指出冲突并问具体取值。只缺部署信息时不要重新询问实现路线和性能选择。

**交接检查。** 将范围、`optim_mode`、`max_opt_rounds`、所有生产 shape 和约束写入本次任务记录，随设计交给后续阶段。`off` 对应 0 轮。`rounds` 和 `if_unmet` 默认 5 轮，用户指定正整数或明确停止规则时以其为准。未要求 Torch 且交付入口无需绑定时记为不适用。开关冲突、缺失或为 `pending` 时返回本阶段补问。禁止从设计示例复制开关默认值。

| 示例输入 | 第一轮动作 |
|---|---|
| “用 Ascend C 开发双卡 FP16 MMRS”，已有环境和接口，未说验收终点 | 只问做到哪一步，等待回复 |
| 已给 Golden、环境、dtype、生产 shape 和开发调优要求 | 直接执行，保留指定语言与全部 shape。未指定轮数按 5 轮，不能因没有性能阈值跳过 |
| “只测已有实现的开箱性能”，环境和 shape 已知 | 直接定位首版并测量，不询问调优。找不到首版时说明缺口，不能把当前版本冒充首版 |
| “调优 3 轮”同时又说“只测不优化” | 只问冲突的交付范围，不能替用户选一项 |

### 通信接口选择

从 CATCCOS 现有实现向下选接口。设计时写清每条通信边使用的 [仓内封装和完成责任](../catccos-ops-code-gen/references/shmem.md#先选仓内封装)。生成、优化和检视都遵守同一约定。C++ 优先复用 CommBackend、CommBlock、Tile 与同步组件，Python CATLASS 优先复用公共通信 helper 和 tla_dist。按本仓手册核对完成语义，涉及设备能力时核实实际构建和调用。新增直接 SDK 调用需说明上层缺口、实际调用层及如何验证完成，不把示例里的 host 或调试接口移到设备数据面。

### 按问题查找知识库

按当前问题进入下表中的 CATCCOS 手册。各阶段的操作、模板和验收口径都在本仓维护。

| 当前问题 | 去哪里看 | 需要带回的结果 |
|---|---|---|
| 环境在哪，能执行到哪一步 | 本页 Phase 0 与 [环境核验](../catccos-ops-compile-debug/references/ascendc-build.md) | 路线、容器边界、版本、终点、缺项 |
| 谁计算、谁搬、槽何时能重写 | [设计契约](../catccos-ops-design/references/design.md) · [任务和资源推演](../catccos-ops-design/references/scheduling.md) | rank 公式、容量、首尾轮和首次复用 |
| 怎么证明没漏块、串卡或重复归约 | [用例与精度](../catccos-ops-testcase-gen/references/case-matrix.md) · [逐卡验证](../catccos-ops-correctness-eval/references/validation.md) | 输入、独立参考、判据、失败坐标 |
| 选哪个 API，怎样等待完成 | [SHMEM 协议](../catccos-ops-code-gen/references/shmem.md) · [Ascend C](../catccos-ops-code-gen/references/ascendc.md) · [TLA_DIST](../catccos-ops-code-gen/references/python-catlass.md) | 实际数据面、同步边、构建目标 |
| 初始化失败、卡死、全零、偶发错 | [首错与打点](../catccos-ops-compile-debug/references/triage.md) · [Python CATLASS 分层调试](../catccos-ops-compile-debug/references/python-catlass-build.md) | 最小复现、首个分叉和复测 |
| 交付版本是否一致 | [检视方法](../catccos-ops-code-review/references/review.md) · [框架接入](../catccos-ops-torch-bind/references/torch.md) | 代码证据、缺陷闭环、真实入口 |
| 怎么公平计时，如何定位和调优 | [对照和口径](../catccos-ops-performance-eval/references/measurement.md) · [采集和解析](../catccos-ops-performance-eval/references/profiling.md) · [通信优化模式](../catccos-ops-performance-optim/references/optimization-patterns.md) · [优化实验](../catccos-ops-performance-optim/references/optimization.md) | R0、慢卡证据、逐轮取舍、同版本终验 |

### 通算任务从哪里开始

从 Phase 0 确定任务边界，再用下文的阶段调度和交接表逐项验收。设计中的 Canonical Python CATLASS 是两条路线共用的算子语义契约。实现语言在统一入口确定。

先从需求和本地环境填 `phase0_intake`，已有答案不重复问。由同一条任务记录传给后续阶段。

| 信息 | 应写入的决定 |
|---|---|
| 算子和业务语义 | `op_name`、按语义确定 `op_kind`（通算融合填 `fused_compute_comm`）、算子顺序、输入输出归属、dtype、累加精度和 layout |
| 路线和工程 | `route=ascendc` 或 `tla_dist`，保留用户指定的语言和框架名称。已写 `cannbot-dsl` 时直接检查指定目录内的实现与工具链，不重复选语言，也不假定它等同于 TLA_DIST。记录仓根与版本、用户实际入口 |
| 执行环境 | SoC、可用的 CANN 环境、编译器、Python、CATLASS/SHMEM 固定版本、容器或本机、可运行的工作目录 |
| 并行与数据 | 目标 rank 数、可用设备列表及映射、拓扑、端口、测试 shape、支持的传输方式。区分计划与实际分配 |
| 验收范围 | `torch_required`、`performance_required`、`performance_auto_optim`、`optim_mode`、基线与目标、`max_opt_rounds`、当前交付终点 |

只做设计可以在没有设备时给出容量假设。需要上板时按实际分配使用空闲设备，限制了容器就把依赖探测、构建、执行和计时放在同一环境。优化请求包含对当前实现的正确性确认和建基线。不要把未选的工程模板、独立 SHMEM 目录名或硬编码卡号当作前提。

### 阶段调度

把 Phase 0 的选择随任务交给每个阶段。例如“在 950 上开发双卡 MMRS，通过 C++ example 调用，并与旧实现比时延”，要传下去的是路线、rank 输入与输出、dtype/layout、shape、指定基线及交付终点。Oracle 同时提供给代码生成与正确性验证。任务中途接手时定位现有设计、二进制、case 和上次结果，复用已有证据。

按下表加载对应阶段目录的 SKILL.md，并将上个阶段的产物交接给它。子代理目录内的 references/ 是该阶段的操作手册。支持子代理委派且任务允许时，可将阶段说明、仓库位置与输入工件交给执行者；在同一会话内也可依次执行。主入口负责选择路线、跟踪结果并在用户指定的终点交付。

| 阶段 | 子代理 | 交接 |
|---|---|---|
| 1 算子设计 | [design](../catccos-ops-design/SKILL.md) | 逐 rank 公式、匹配的组件与设计文档；只需方案时到此交付 |
| 2 用例与 golden 生成 | [testcase-gen](../catccos-ops-testcase-gen/SKILL.md) | case 矩阵、独立 golden 和 checker |
| 3 算子代码生成 | [code-gen](../catccos-ops-code-gen/SKILL.md) | 按已选路线交付源码、入口与构建命令 |
| 4a 编译与故障定位 | [compile-debug](../catccos-ops-compile-debug/SKILL.md) | 交付可运行产物；失败时保留首个诊断 |
| 4b 正确性验证 | [correctness-eval](../catccos-ops-correctness-eval/SKILL.md) | 逐 case 和逐 rank 的状态、误差、日志 |
| 5 代码走读 | [code-review](../catccos-ops-code-review/SKILL.md) | 实现与设计一致性及需回归的用例 |
| 5.5 Torch 接入 | [torch-bind](../catccos-ops-torch-bind/SKILL.md) | 按需交付框架接口、Meta 和 Torch 回归 |
| 6 性能基线采集 | [performance-eval](../catccos-ops-performance-eval/SKILL.md) | `performance_required=true` 时交付同条件端到端基线与原始样本 |
| 6.5 性能优化迭代 | [performance-optim](../catccos-ops-performance-optim/SKILL.md) | 按 `optim_mode` 交付逐轮假设、复测与保留/撤回记录 |

### CATCCOS 原工作流如何选择实现

- **标准 GEMM + 通信。** design 给出需求字段、可运行的逐 rank 语义脚本与模板匹配结论。精确匹配时复用 kernel，code-gen 重点生成 Config、host/device 和 example。跨架构复用先查 ArchTag、dtype、tile 容量和通信后端。
- **已有 Legacy C++ kernel 要改 TLA 布局。** 从原 kernel 推导索引、tile 和同步约束，在 C++ 路线上派生实现，沿原调用入口验证。用户选 Python CATLASS（tla_dist） 时走 Python kernel、IR、设备 lowering 和 launch 的调用链。两种使用 TLA 的场景各有自己的构建与验证入口。
- **全新通信顺序或替换 transport。** 无匹配模板时先按设计实现 kernel，再组装 Config 和 example。UDMA 替换比较原 MTE 与对应 UDMA 实例，明确本地/远端搬运、参与子核、quiet 和 host 引擎设置。接入批量测试时将同一 case 走 `tests/dynamic_tiling` 的注册和启动路径。
- **已有实现的修复或优化。** 用任务提供的失败 case 或 Round 0 作为入口。核对它是否对应当前代码与设备。证据缺在哪一层就从那一阶段补，沿影响范围回归。

### 怎样判断能进入下一个阶段

1. **设计 → 生成。** 先能解释任一 rank 的输出，再用至少一组可手算的输入确认 golden。设计要标明对称区布局、有效尾块、生产者、可见性和复用条件。只要求方案对齐时，到设计为止。
2. **生成 → 真机验收。** 找到调用者实际使用的入口、命令和 case。C++ 构建验证对应的 device/example 目标；Python CATLASS 分开记录前端 IR、设备编译和 launch。所有需要输出的 rank 均应可见。
3. **正确性 → 走读与性能。** 每项承诺的功能 case 都有逐 rank 结果或明确的阻塞原因。若只有 smoke，报告 smoke 覆盖，继续补齐功能矩阵。性能比较使用已验证、语义等价的基线和候选。
4. **优化 → 最终交付。** 每轮记录变更、正确性、同条件性能和取舍，最终版本重新验收。如果动到框架 ABI、stream、workspace 或影响 Torch 的 tiling，重跑框架回归。

### 一次完整生成任务的交接表

把以下相对路径理解为本次算子的工件位置。优先复用已有测试、算子目录或指定的运行目录，源码仍放到本仓正常入口。报告可以合并为同一份文件中的具名章节，保留逐项证据和路径。避免把每次运行的日志或数据提交进 Skill 目录。

| 阶段 | 进入下游前核对的实物 | 不满足时怎么处理 |
|---|---|---|
| 0 → 1 | `phase0_intake` 中的语义、实现语言、交付开关和资源范围 | 从仓中补全可探测项，只澄清影响结果的歧义 |
| 1 → 2 | `docs/design.md` 含逐 rank 契约、`schedule.compute`、能力缺口、容量、同步和 baseline 选择 | 地址、归约初值或交接条件未定时先改设计 |
| 2 → 3 | `cases.json` 或等价用例表、独立生成器、checker、批量入口及正反样本自测 | 对错样本都通过时先修 oracle |
| 3 → 4 | 目标实现、正常调用入口、算子使用说明、构建方法、要求性能时的对照入口 | 给出缺失层次，不能用示例原版的产物替代新实现 |
| 4a → 4b | 同版本构建、最小 smoke、各 rank 进程状态。Python CATLASS 同时记录 IR 和设备编译 | 对应首个失败点修复并重跑 |
| 4b → 5 | `case_matrix_report.md`、`correctness_report.md`，设计承诺的非性能 case 和不变量逐项通过 | 缺 rank、中档未测或仅 smoke 时留在 Phase 4。记录受阻范围 |
| 5 → 5.5 / 6 / 7 | `review-report.md` 的 `interim` 结论覆盖完整实现和正确性 | 修复后按影响范围回到 Phase 1–4，再走读 |
| 5.5 → 6 / 7 | 选了 Torch 时核对扩展、schema、Meta 和多卡调用结果 | native 通过不能代替框架回归 |
| 6 → 6.5 / 7 | 要求性能时有 `performance_report.md`、全部指定场景的原始样本（未指定时用 S/L）、约定基线和判定结果 | 开箱对比使用首版。要求外部对照但缺失时单独报告该项受阻 |
| 6.5 → 7 | `rounds` 必须执行，`if_unmet` 在未达标时执行。记录每轮机制、复测、取舍和最佳版精度复验 | 资源受阻时交付已有证据和剩余轮次，不把计划数记为完成数 |

跳过条件阶段要写明缘由。定位问题、单阶段请求或恢复旧任务只补相关证据。一次完整交付按表核对已完成的前置项。语义、分片或精度发生变化时更新设计、用例和基线。实现、编译参数或调度变化时给构建和测试换版本标识，重新验证受影响路径。

### 失败后如何续做

| 现场 | 退回位置与恢复依据 |
|---|---|
| Python CATLASS 出 IR 但 transport 没有设备 lowering | 回到 design/code-gen，交付 IR 和诊断，确认目标是否需要调整 |
| 所有 rank 均启动，个别 rank 结果或尾块有错 | correctness-eval 固定 seed 和首错坐标，design/code-gen 对照源、目的和 slot，再重跑相同 case |
| native 正确，Torch 入口报错 | torch-bind 核对 schema、Meta、当前 stream 和 Params，重跑框架调用 |
| 优化后部分 shape 变慢 | performance-optim 比对原始样本和时间线，按目标保留或撤回该轮候选，再测交付版本 |

### 阶段计时与交付检查

每个实际阶段在任务目录的文档中记录开始时间、结束时间、耗时、版本、结论和产物路径。用同一时钟和时区，跨阶段累计按时间差计算，不把并行子任务耗时相加。记录等待与阻塞原因。用户要求逐阶段文档时每阶段落一份文件，不能只写聊天摘要。

- `t0` 为首次环境确认或开发开始时刻，`t1` 为首次达到约定精度要求的时刻，`t2` 为调优完成且最终版本精度复测通过的时刻。开箱时间为 `t1-t0`，调优耗时为 `t2-t1`。时间戳缺失时标明未知。
- 在 `t1` 冻结源码、配置和产物标识。Phase 6 用该版本测开箱性能，后续检视修复和调优不能覆盖首版。首次通过后若发现正确性问题，标记原结果失效并另建有效基线。
- 进入 Phase 7 前按范围逐项核对。要求测性能时每个指定 shape 都要有开箱结果。要求优化时还需逐轮记录、最终版本同场景对比及精度复测。仅 `off` 或有证据证明 `if_unmet` 已达标时才能按约定省略调优。缺证据标为未完成并回到对应阶段。

### Phase 7　交付与恢复点

Phase 7 由主入口汇总改动文件、可复现命令、已通过的 case、性能结果和未验证项。续做现有算子时从所需阶段进入并核对已有证据。编译失败返回对应实现路线；数值异常回查地址、同步和 oracle；仅框架调用失败回到 Torch 包装层。性能优化每轮经过构建、正确性回归与相同基线复测，如改动影响框架 ABI，再走框架回归。

按以下顺序完成 `docs/delivery_summary.md` 或同名交付章节，并将关键结果直接呈现给用户。

1. 记录最终源码版本、改动列表、设计路径、设备与依赖版本、环境、实际构建和执行命令，明确从哪个目录运行。
2. 对照 Phase 0 开关逐行检查实物。列出矩阵总数和 PASS/FAIL/DEFER/SKIP、失败 case 与 rank、复现命令和日志路径。没有设备的任务只报告已验证层次。
3. 由 code-review 在原报告上执行 `final` 走读。补当前版本的 Torch 结果、指定场景的时延表和适用的带宽表、优化各轮相对 R0 的变化以及最终代码的统一复测，标清不适用项。
4. 根据约定终点给出已完成、未达目标或受阻的结论。记录尚未验证的后端、shape 和下一次要跑的最小命令。设计开关、代码版本与报告不一致时回到首次偏离的阶段补证据。
