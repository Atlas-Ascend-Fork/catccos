---
name: catccos-ops-code-gen
description: 根据已确认的 CATCCOS 设计、实现路线和 case 生成 Ascend C/C++ 或 Python CATLASS（tla_dist） 算子源码及可运行入口。
---

# Phase 3　算子代码生成

**输入**：已选定的实现路线（`ascendc` 或 `tla_dist`）、`docs/design.md`、参考样例、`cases.json` 及独立 golden。

---

## 1. 通用原则：先选层，再写码

1. **优先复用仓内封装**：动手前先读 [CATCCOS 封装选择表](references/shmem.md#先选仓内封装)。算子层按已有类型调用，禁止把 Tile 或后端内部的 SHMEM 实现直接复制到 kernel 中；明确区分 Host 生命周期、设备数据面、诊断接口与调用方负责的完成动作。
2. **最小改动原则**：从设计文档提取逐 rank 公式、读写图、tile/stride、对称区大小，找到同 SoC、通信方向最相近的样例走读一遍（`host → 参数转换 → kernel → 通信原语`）：
   - 已有 kernel 支持目标语义 → **直接复用**；
   - 仅改 dtype / layout / tile → **只改 Config**；
   - 生产/消费顺序或通信后端改变 → **新建/派生独立 kernel**（保持原实现不变）。
3. **禁止“假融合”**：设备标量三重循环、AIV 点乘或 Host 分步调用均不能代替融合的 AIC 计算。先让独立计算块和单次通信各自可查，再串成单槽协作，最后扩展到多槽流水、尾块和重复调用。
4. **保留测试与基线入口**：沿用 Phase 2 的输入与 golden 做首轮联调；若任务要求性能测量，同步预留独立基线与计时入口（见 [性能手册](../catccos-ops-performance-eval/references/measurement.md)）。

---

## 2. 路线 A · Ascend C/C++ 与 CATLASS

按 **“计算组件 → 通信与调度 → Kernel ABI → 示例入口 → 传输后端核对”** 5 步依次组装：

### Step 1：组装计算组件（Config）
在 `examples/<op>/<op>_device.h` 中参考同架构样例配置 `ArchTag`、`MmadDispatchPolicy`、`L1TileShape`、`L0TileShape`、`TileCopy` 和 `BlockMmad`（优先级：**TLA-first**）：

```cpp
using MmadDispatchPolicy = Catlass::Gemm::MmadPingpong<ArchTag, ENABLE_UNIT_FLAG>;
using L1TileShape = tla::Shape<tla::Int<M0>, tla::Int<N0>, tla::Int<K0>>;
using L0TileShape = tla::Shape<tla::Int<M0>, tla::Int<N0>, tla::Int<64>>;
using TileCopy = Catlass::Gemm::Tile::PackedTileCopyTla<
    ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC>;
using BlockMmad = Catlass::Gemm::Block::BlockMmadTla<
    MmadDispatchPolicy, L1TileShape, L0TileShape,
    ElementA, ElementB, ElementC, void, TileCopy>;
```

- `L1TileShape` 决定 L1 组织的 M/N/K 分块；`L0TileShape` 决定 Cube 内层消费分块。
- 调整 `K` 深度或 dtype 后，重新核对 L1 / L0A / L0B / L0C 容量与 K 尾块。

### Step 2：配置通信与调度
- 从匹配样例的 `BlockComm`、`scheduler` 和 kernel 实参确认 `Put/Get` 方向、peer 含义与本地副本处理。
- 对每个 tile 显式计算有效行列、源/目的 stride 后再构造视图；所有 rank 的对称内存分配顺序和字节数必须一致，并按在途轮数预留缓冲槽。

### Step 3：接入 Kernel ABI 与同步
- 在 `include/catccos/dgemm/kernel/` 复用或新增 kernel，逐项核对参数传递链：`Arguments → ToUnderlyingArguments → Params`。
- 对照 `operator()<AscendC::AIC>` 与 `AIV` 分工，写清每个 `wait` 的发布者、完成范围和同槽复用事件（**先通信后计算**与**先计算后通信**的信号方向相反，必须按当前算子重新推导，避免盲抄）：
  - **先通信后计算**（如 AGMM 双槽）：AIV 写入并确保跨 rank 可见 → 发 `ready` → AIC 等待并消费完该槽 → 发 `release` → AIV 覆写该槽前等 `release`。
  - **先计算后通信**（如 MMRS）：AIC 先产出局部乘积 → 发通知 → AIV 拉取/归约并排空 → 通知下轮复用。

### Step 4：搭建 Example 与构建入口
- 在 `examples/<op>/` 串起 `*_device.h`、`*_host.h`、`main.cpp`、`CMakeLists.txt` 及 `scripts/build.sh`、`scripts/run.sh`，确保顶层 `examples` 构建可发现该目标。
- Host 侧校验 dtype、维度顺序和 workspace 容量；在 SHMEM 初始化成功后分配资源，等待设备全部完成后再销毁；输出按 rank 留出可独立校验的文件。

### Step 5：核对传输后端（MTE / RDMA / UDMA）
- 确认 Host 侧选择的通信引擎与设备侧模板一致。
- 若使用 **UDMA** 变体（详见 [UDMA Put/Get 改造](references/cpp-udma.md)）：`CommBlock` 通过 `resource` 构造（无 `Params`）、UB 预留每槽 256 B WQE scratch，并按该特化约定逐 peer 排空后再通知下游消费者。

---

## 3. 路线 B · Python CATLASS（tla_dist）

以 `python/tla_dist_dsl/examples/fusion_ops/` 下同通信顺序的样例为骨架（如 `matmul_reduce_scatter.py`），按 5 步完成生成：

1. **先查设备支持能力**：检查 `catccos/tla_dist/_comm.py` 与 `csrc/mlir/lib/Passes/TlaDistLowerCommPass.cpp`（相对 Python CATLASS 根目录），确认目标算子需要的原语、作用域、传输后端（MTE/RDMA/UDMA）、dtype、stride 和构建开关在当前版本是否真的支持。如果前端能写但设备端未实现，如实写入设计缺口并请用户确认，**不得静默替换后端**。
2. **校验参数并搭好双核框架**：写参数校验函数，在编译前检查维度整除关系、对称区与暂存缓冲容量；再用 `@tla.kernel` 定义核入口，把 `with tla.cube():`（矩阵计算侧）和 `with tla.vector():`（通信搬运侧）各自用到的 tensor、layout 和地址空间划分清楚。
3. **填入计算与通信逻辑**：优先复用同族现成的 `block_mmad`、`block_comm` 以及公共搬运路径（如 `examples/common/comm/block/hierarchical_copy.py`），封装成 `@tla.jit` 函数放进 `cube()` 和 `vector()` 中，避免在调度循环里零散拼装底层原语。
4. **理清初值与三级信号配对**：
   - **累加初值**：做归约累加（ADD）前，必须确保输出位置已有明确的本地贡献（只算一次）或已清零，避免多加或残留上轮脏数据；
   - **卡内 UB 槽配对**：每个 UB 中转缓冲（`ub_workspace`）必须绑定独立的 `event_id`（通知数据已装入 UB）和可用信号（通知已写回、可覆写下一轮），多槽轮换时不能串号；
   - **同卡 / 跨卡同步**：确保每一次“等待（wait）”都有唯一匹配的“通知（set / sync_all）”——包括 AIC 写完通知 AIV、搬运前确认所有 rank 就绪、搬运后确认所有 rank 读完再复用槽位。
   ```python
   # 单槽 GET+ADD 调用示意（外层须配套信号初始化、另一槽与最终等待）
   tla.wait_flag(flags.remote_available_0)
   remote_ub = tla.make_tensor_like(buffers.remote_ub_ptr_0, workspace_tile, tla.arch.RowMajor)
   tla_dist.get_nbi(
       output_tile, workspace_tile, pe,
       tla_dist.params.MTERemoteCopyParams(
           atomic_mode=tla.params.AtomicMode.ADD,
           ub_workspace=remote_ub, event_id=flags.remote_submit_0,
       ),
   )
   tla.set_flag(flags.remote_available_0)
   ```
5. **接入分布式启动入口**：优先复用 [common.shmem_utils](references/python-catlass.md#组织一次分布式执行) 完成分组、初始化与路由检查（已有运行时不重复初始化），串起等尺寸 symmetric tensor、`tla_dist.compile`、launch、同步与结果导出，并同时提供 **IR dump 命令**与**真机执行命令**供 Phase 4 分层验证。

---

## 4. 生成文档与交给编译阶段前自查

完成源码生成后，同时输出目标算子的使用说明（支持范围、依赖、shape 顺序、构建/验证/性能入口与限制），并逐项自查：

- [ ] **路径核对**：从 Host 的一组具体输入一路追到输出 shard 的首元素，确认所选路线的 API 参数顺序无误。
- [ ] **单路径与完整性**：主路径统一清晰，无废弃代码；事件对、容量、尾块、空任务核与归约初值语义完整。
- [ ] **依赖真实可用**：确认 `3rdparty/catlass`、`3rdparty/shmem` 等子模块已就绪，且机器码依赖的接口在当前版本确有实现。
- [ ] **交接信息齐全**：已向 `compile-debug` 明确本次新增/复用的入口、构建目标、实际编译命令、所需环境及首个 smoke case。若受环境或后端能力阻塞，明确标注已完成层次与失败诊断。

**交付与下一步**：源码变更、算子使用说明、正常调用入口与编译命令 → 交给 `catccos-ops-compile-debug`。

---

## 操作手册

- [CATCCOS 通信封装、同步与归约协议](references/shmem.md)
- [Ascend C 路线与组件选择](references/ascendc.md)
- [Config 模板](references/cpp-config.md)
- [Kernel 与通信流水](references/cpp-kernel.md)
- [Host、CMake 和示例生成](references/cpp-example.md)
- [UDMA Put/Get 改造](references/cpp-udma.md)
- [Python CATLASS 原语和 kernel 生成](references/python-catlass.md)
