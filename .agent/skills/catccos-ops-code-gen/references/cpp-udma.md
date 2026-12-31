# Ascend 950 UDMA 改造：Put 与 Get 两种流水

本章覆盖 C++ 已有后端。先在当前源码中核实文中的参考实现与可用原语；Python CATLASS 的 UDMA 设备能力单独见 [Python CATLASS](python-catlass.md)。

## 核心原则

> **不修改原算子文件**。UDMA 版本作为独立的新 Kernel / 新 Example 并行共存，与原 MTE 版本互不影响。

## 知识库依赖

使用本节时必须阅读以下参考文件（已存在的 UDMA 替换范例）：

| 类型 | 原算子 | UDMA 替换后 | 参考价值 |
|------|--------|------------|---------|
| 先通信后计算 (Put) | `include/catccos/dgemm/kernel/ascend950_allgather_matmul.hpp` | `include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp` | Put 模式改造范本 |
| 先通信后计算 (Put) Example | `examples/ascend950_allgather_matmul/` | `examples/ascend950_allgather_matmul_udma/` | 完整 Example 范本 |
| 先计算后通信 (Get) | `include/catccos/dgemm/kernel/ascend950_matmul_alltoall.hpp` | `include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp` | Get 模式改造范本 |
| 先计算后通信 (Get) Example | `examples/ascend950_matmul_alltoall/` | `examples/ascend950_mxfp8_matmul_alltoall/` | 完整 Example 范本 |

同时阅读用户**待替换的原算子**的 Kernel hpp 和 Example 全部文件。

## UDMA 基础设施（已存在，直接复用）

UDMA 后端的基础设施已在仓库中实现，**无需新建**，直接引用：

| 组件 | 路径 | 说明 |
|------|------|------|
| `CopyTransport::Udma` 枚举 | `include/catccos/detail/remote_copy_type.hpp` | `enum class CopyTransport {Mte, Rdma, Udma}` |
| `AtlasCommUdmaRemoteCopy` 策略 | `include/catccos/comm/comm_dispatch_policy.hpp` | UDMA 通信 dispatch policy |
| `TileRemoteCopy<...,Udma>` 特化 | `include/catccos/comm/tile/tile_remote_copy.hpp` | Put/Get 两个特化，调用 `aclshmemx_udma_put_nbi`/`aclshmemx_udma_get_nbi`，由调用 kernel 决定何时逐 peer 执行 `aclshmemx_udma_quiet` |
| `CommBlock<AtlasCommUdmaRemoteCopy<...>>` 特化 | `include/catccos/comm/block/comm_block_remote_copy.hpp` | UDMA 版 CommBlock，payload 在 GM 间传输；UB 另留每槽 256 B 的 WQE scratch |

## 通用踩坑清单（必读）

以下问题在 UDMA 后端改造中反复出现，改造时**逐条对照检查**（具体字段名以目标算子实际源码为准，括号内为仓内常见示例）：

### 坑 1：UDMA CommBlock 没有 Params 结构体

`CommBlock<AtlasCommUdmaRemoteCopy<...>>` 的特化**没有** `Params` 内嵌类型、没有 `BlockShape()` 方法、构造函数接收 `Catlass::Arch::Resource<ArchTag>& resource`，从 UB 分配 WQE scratch。

- `typename BlockRemoteComm::Params` → **编译错误**
- `BlockRemoteComm blockRemoteCopy(resource, params.xxx)` → **编译错误**
- 正确：`BlockRemoteComm blockRemoteCopy(resource);`（只传 resource）

**对策**：Params 中的 `blockCommParams` 类型别名必须取自 **MTE 版 BlockLocalComm**，而非 UDMA 版：
```cpp
using BlockLocalCommParams = typename BlockLocalComm::Params;  // ✅ 从 MTE CommBlock 取
// using BlockRemoteCommParams = typename BlockRemoteComm::Params;  // ❌ 不存在
```

### 坑 2：ProblemShape 可能不暴露 `.m()`

部分变长/融合算子的 `ProblemShape`（如 `AllToAllVAllGatherProblemShape`）可能只暴露部分维度（如 `.k()` / `.n()`），**没有 `.m()`**，而 `M` 藏在私有成员中不可访问。

**对策**：在 Params 结构体新增 `uint32_t totalM` 字段，从 `ToUnderlyingArguments` 传入 `args.gemmShape.m()`：
```cpp
struct Params {
    // ...
    uint32_t totalM;  // ← 新增
    // ...
};
// ToUnderlyingArguments 中：
return Params(..., args.gemmShape.m(), ...);
```

### 坑 3：DistRowMajor::GetOffset 接收 DistMatrixCoord，不是 MatrixCoord

当 symmetric layout 是 `DistRowMajor` 时，`GetOffset` 的参数类型是 `DistMatrixCoord`（3D：row, col, rank），**不是** `MatrixCoord`（2D）。

```cpp
// ❌ 编译错误：MatrixCoord 不匹配 DistMatrixCoord 参数
MatrixCoord offsetDst{rankIdx * commShapeM, 0};
auto gmBlockDst = gmSymmetric[layoutTagSymmetric.GetOffset(offsetDst)];

// ✅ 正确：DistMatrixCoord 定位本卡 slot 起点
DistMatrixCoord offsetDst{0, 0, rankIdx};  // row=0, col=0, rank=本卡
auto gmBlockDst = gmSymmetric[layoutTagSymmetric.GetOffset(offsetDst)];
```

> [!NOTE]
> `GetTileLayout` 有两个重载：接收 `DistMatrixCoord` 返回 `DistRowMajor`，接收 `MatrixCoord` 返回 `RowMajor`。UDMA shape 用 `MatrixCoord` 调 `GetTileLayout` 是正确的。

### 坑 4：改变传输粒度后仍沿用旧的进度计数

原来每个 block 发布一次，现在每 peer 整窗提交一次。若接收侧仍等待原 block 数，可能永远等不到。先从实际 scheduler 导出每轮、每个 peer 的有效任务和通知次数。对变长分发保留 [TilePeerProgress 协议](shmem.md#示例二按块发布和按轮归还)，必要时按新完成粒度同步修改两端。不要用一次普通 PUT 覆盖多个来源的进度槽。

### 坑 5：把均匀通信的会合方式套到变长算子

均匀通信（如均匀 AGMM）的全组双会合要求每个 rank 每轮都到达，提交方在后一次会合前完成所有目标的 UDMA。变长任务须先判断同步范围和旧槽归还者；只有能逐项证明替代协议等价时才移除旧计数。分层多队列参考 `TileHierarchicalReady`，不能靠默认队列的一次等待覆盖所有 QP。

### 坑 6：变长 / 分组场景下源地址和 shape 必须按远端 rank 动态计算

当原版逐 block 发送的源偏移经过非恒等重映射（例如 `RemapperSrc` 按远端 EP 组查 `inputOffsetList[dstEpIdx]`）时，**不同远端 rank 对应的源数据在 GM 中起点不同**。改为 UDMA 整窗提交时，不能使用固定 `{commIdx * commShapeM, 0}`，必须按目标 rank 的分组信息查询实际起点与剩余长度：

**正确做法**（在 UDMA 循环内，按远端 rank 计算）：
```cpp
auto dstEpIdx = remoteRankIdx % params.problemShape.epSize();
auto epSplit = scheduler.inputSplitList[dstEpIdx];    // 该 EP 总 token 数
auto epOffset = scheduler.inputOffsetList[dstEpIdx];  // 该 EP 在 GM 中的起点

// 本轮该 EP 实际剩余 token 数（最后几轮可能 < commShapeM）
uint32_t remaining = (epSplit > commIdx * commShapeM)
    ? (epSplit - commIdx * commShapeM) : 0;
uint32_t actualTokens = Min(commShapeM, remaining);
if (actualTokens == 0) continue;  // 该 EP 本轮没有数据要发

auto udmaActualShape = MatrixCoord{actualTokens, params.problemShape.k()};
MatrixCoord offsetSrc{static_cast<uint32_t>(epOffset) + commIdx * commShapeM, 0};
```

> [!IMPORTANT]
> `inputSplitList` 和 `inputOffsetList` 是 scheduler 的 public 成员，在构造时填充。scheduler 是 AIV 函数的局部变量，各 subcore 要在自身执行路径上完成初始化，不能假定可读取另一子核的局部栈。

---

## 两大改造模式

### 改造前：判定算子类型

阅读原算子 Kernel 的 `void operator()<AscendC::AIV>(Params &params)` 内部实现，确定通信方向：

| 通信方向 | 判定依据 | 改造模式 |
|----------|---------|---------|
| **Put**（本卡 GM → 远端 SHMEM / 本卡 SHMEM） | AIV 中 `allGather`/`blockComm` 的 dst 是远端 `gmSymmetric`，src 是本卡 `gmA` | **模式 A：先通信后计算** |
| **Get**（远端 SHMEM → 本卡 GM） | AIV 中 `blockRemoteCopy` 的 src 是远端 `gmSymmetric`，dst 是本卡 `gmD` | **模式 B：先计算后通信** |

---

## 模式 A：先通信后计算（Put 模式）

**参考范本**：`ascend950_allgather_matmul` → `ascend950_allgather_matmul_with_udma`

### A1. 改造 Kernel hpp

新建 `include/catccos/dgemm/kernel/<原算子名>_with_udma.hpp`，基于原 Kernel 修改：

#### A1.1 新增模板参数

在原 Kernel 模板参数列表中新增 UDMA 通信 Block 参数：

```cpp
template <
    class ProblemShape_,             // 若有
    class BlockMmad_,
    class BlockLocalComm_,            // 原有通信 Block → 重命名为 Local（MTE 本卡）
    class BlockRemoteComm_,           // ← 新增：跨卡 UDMA 通信
    class BlockMmadScheduler_,
    class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_
>
class <KernelName>WithUdma {
```

#### A1.2 类型别名

```cpp
using BlockLocalComm = BlockLocalComm_;
using BlockRemoteComm = BlockRemoteComm_;
using BlockLocalCommParams = typename BlockLocalComm::Params;  // ✅ 从 MTE 版取 Params
// BlockRemoteComm 没有 Params，不取
```

#### A1.3 Params 结构体改动

```cpp
struct Params {
    // ... 原有字段 ...
    uint32_t totalM;              // ← 新增（坑2：ProblemShape 不暴露 .m()）
    BlockLocalCommParams blockCommParams;  // 类型来自 MTE 版 BlockLocalComm
    GM_ADDR ptrSymmetric;
    // 仅按所选进度协议传入对应的同步区与后端参数。
    // ...
};
```

ToUnderlyingArguments 中传入 `args.gemmShape.m()` 作为 `totalM`。

#### A1.4 AIC 与 AIV 的交接

对照参考实现 [ascend950_allgather_matmul_with_udma.hpp](../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp) 的 AIV 循环：AIC 等本槽 `ready`，计算结束后按实际复用条件归还；AIV 覆写第 `j` 轮的槽前，若 `j >= WORKSPACE_STAGES`，先等第 `j - WORKSPACE_STAGES` 轮消费者结束。对新接入的可选后端按 [CommBackend 约定](shmem.md#示例一同一-agmm-的两种地址传递方式) 实现全组会合，原生模板按原有参与范围保留同步点。

#### A1.5 AIV 分工与调用顺序

以已绑定 MTE 和 UDMA Block 的 Put 模式为例（可对照 [device 头](../../../../examples/ascend950_allgather_matmul_udma/ascend950_allgather_matmul_udma_device.h) 的 `TileLocalCopy`、`TileRemoteCopy`），具体算子按实际特化签名调整：

1. 用每轮有效 `M` 与 `K` 更新通信调度器。首个跨 rank 会合放在同槽归还之后、数据核分支之前，确保目标槽偏移由 `(stageId, 本 rank, 0)` 等当前布局决定。
2. 本地 MTE Block 配对 `InitBlockLoop` 和 `FinalizeBlockLoop`。subcore 0 按 `GetRealCore / GetCoreLoop` 分配任务，跳过非本地目标，按实际尾块切片。全体应到达的同步点不能放入有效任务分支。
3. subcore 1 负责 UDMA。若以 `aicoreIdx` 映射目标并跳过 self，需确认逻辑核足以覆盖 rank；不足时须推导按实际 worker 数跨步的 peer 循环。均匀场景取整轮有效矩形，变长/分组场景按坑 6 动态计算偏移和长度。
4. 从本地对称基址切出目的视图。以下为视图构造完成后的通用调用示意（UDMA Block 内部转发给 Tile，调用方只处理该特化留下的完成责任）：

```cpp
udmaCommBlock(gmBlockSrc, layoutBlockSrc, gmBlockDst, layoutBlockDst,
              udmaActualShape, remoteRankIdx);
// 普通 UDMA 特化未封装 payload 完成，示例使用默认队列。
aclshmemx_udma_quiet(remoteRankIdx);
```

5. 提交方排空后所有参与者再会合，最后按原有 PIPE_MTE3 跨核 flag 发布 AIV→AIC ready。不能在首次提交后就发布。

### 同步机制改造（关键）

| 原协议 | 应当保留或复用的部件 | 验证 |
|---|---|---|
| 可选后端的全组会合 | `commBackend.CrossRankSync()` | 保持已有 Init、rank 和有效参与者，禁止在通用 kernel 固定 SHMEM 后端 |
| 单 peer 整轮 GET、逐块 PUT | TilePeerProgress 的 FinishRound/ExpectRound 或 AddBlock/ExpectBlocks，最后 WaitTotal | 空 peer、首轮、同槽复用、所有发者数与等待数匹配 |
| 分层 PUT 的末批通知 | TileHierarchicalReady 的 Notify/WaitAll 和配套的分层 CommBlock | lane 数、通知源有效期、每个队列完成责任 |

不额外手写远端进度地址和 signal 轮询。若目标已有不同协议，先对照原实现核实握手与内存保序，再选择是否替换。

### A2. 改造 device.h

```cpp
struct <OpName>UdmaConfig {
    using ArchTag = Catlass::Arch::Ascend950;
    // ... MmadDispatchPolicy, TileShape, BlockMmad 与原版相同 ...

    using RemoteSrcType = AType;
    using RemoteDstType = AType;
    using CopyDirect = Catccos::detail::CopyDirect;
    using CopyTransport = Catccos::detail::CopyTransport;
    using TileScheduler = Catlass::Epilogue::Tile::EpilogueIdentityTileSwizzle;

    // ★ 本卡通信：MTE
    using TileLocalCopy = Comm::Tile::TileRemoteCopy<ArchTag, IS_DYNAMIC, RemoteSrcType,
        RemoteDstType, void, CopyDirect::Put, CopyTransport::Mte>;
    using LocalCommDispatch = Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;
    using BlockLocalComm = Comm::Block::CommBlock<LocalCommDispatch, RemoteSrcType,
        RemoteDstType, void, TileLocalCopy, TileScheduler>;

    // ★ 跨卡通信：UDMA（注意：无 void 和 TileScheduler 参数）
    using TileUdmaCopy = Comm::Tile::TileRemoteCopy<ArchTag, IS_DYNAMIC, RemoteSrcType,
        RemoteDstType, void, CopyDirect::Put, CopyTransport::Udma>;
    using RemoteCommDispatch = Comm::AtlasCommUdmaRemoteCopy<ArchTag, UB_STAGES>;
    using BlockRemoteComm = Comm::Block::CommBlock<RemoteCommDispatch, RemoteSrcType,
        RemoteDstType, TileUdmaCopy>;

    // ★ Kernel 模板接收两个通信 Block
    using Kernel = DGemm::Kernel::<KernelName>WithUdma<ProblemShape, BlockMmad,
        BlockLocalComm, BlockRemoteComm, BlockMmadScheduler, BlockScheduler, WORKSPACE_STAGES>;

    using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>;
};
```

> [!NOTE]
> `BlockLocalComm`（MTE）的 `CommBlock` 模板有 6 个参数（含 `void` + `TileScheduler`），`BlockRemoteComm`（UDMA）只有 4 个参数（无 `void` + `TileScheduler`）。

### A3. 改造 host.h

- 基本复制原 host.h
- `GetActualKernelType()` 返回新的 `CocCommType::<OP_NAME>_UDMA` 枚举
- `REGISTER_OPERATOR` 字符串改为 `"<OpName>Udma"`

### A4. 改造 main.cpp

```cpp
// ★ 1. 设置 UDMA 数据操作引擎
set_attr(rankId, rankSize, SHMEM_MALLOC_MAX_SIZE, ipPort.c_str(), &attributes, &default_flag_uid);
attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

// ★ 2. symmetric 内存分配用 shmem_malloc
void *symmPtr = shmem_malloc(SHMEM_BUFF_BYTES);
```

---

## 模式 B：先计算后通信（Get 模式）

**参考范本**：`ascend950_matmul_alltoall` → `ascend950_matmul_alltoall_mx_slice_n`

### B1. 改造 Kernel hpp

#### B1.1 AIC —— 确保计算结果在 symmetric 连续排布

> [!IMPORTANT]
> Get 模式核心难点：AIC 计算结果在 symmetric memory 中必须**连续**，否则 UDMA 无法整体打包。

若原版计算结果不连续（如按 targetRank 分块导致交织），需修改 AIC 写入策略确保连续排布。

#### B1.2 AIV 通过 UDMA Block 拉取

1. 等对应 stage 的 AIC 完成 FIX，按所选通信后端进行生产就绪会合。所有 rank 的源槽被发布后才可读。确认 self 已写入最终位置还是也需本地拷贝。
2. 以 `BlockComm blockRemoteCopy(resource)` 构造普通 UDMA GET Block。给每个有效来源分配唯一任务。用本地对称区中与远端同构的视图描述源，按目标 shard、stage 和实际 stride 切片，目的指向本地独占区。按源 rank 归属确定目标偏移，尾轮仅传有效区域。
3. 对于各来源写独占片段的拼接，调用顺序如下。非默认队列或分层后端按各自的完成协议替换，不能重复套用。

```cpp
blockRemoteCopy(gmBlockSrc, layoutBlockSrc, gmBlockDst, layoutBlockDst,
                actualCommBlockShape, remoteRankIdx);
aclshmemx_udma_quiet(remoteRankIdx);
```

4. 多来源归约不能将普通 GET 并发写进同一位置。按 [多来源归约](shmem.md#多来源归约的三种写法) 选择独占暂存再归约，或保留支持 ADD 的 MTE 路径。末位读者完成后通过原协议归还源槽，避免下一轮 AIC 提前覆盖。

### B2. 改造 device.h

```cpp
using TileRemoteCopy = Comm::Tile::TileRemoteCopy<ArchTag, IS_DYNAMIC, RemoteSrcType,
    RemoteDstType, void, CopyDirect::Get, CopyTransport::Udma>;
using CommDispatchPolicy = Comm::AtlasCommUdmaRemoteCopy<ArchTag, UB_STAGES>;
using BlockComm = Comm::Block::CommBlock<CommDispatchPolicy, RemoteSrcType,
    RemoteDstType, TileRemoteCopy>;
```

### B3/B4. host.h 和 main.cpp

与模式 A 的 A3/A4 相同。

---

## 完整文件清单

### 新建文件

```
include/catccos/dgemm/kernel/<op_name>_with_udma.hpp
examples/<op_name>_udma/
├── CMakeLists.txt              # catccos_example_add_executable, CATLASS_ARCH=3510
├── <op_name>_udma_device.h     # UDMA Config
├── <op_name>_udma_host.h       # Operator + 新 CocCommType
├── main.cpp                    # ACLSHMEM_DATA_OP_UDMA + shmem_malloc
└── scripts/
    ├── build.sh                # -soc_type Ascend950, -DCATLASS_BISHENG_ARCH=a5
    ├── run.sh                  # gen_data → 多rank启动 → verify
    └── test_shapes.csv         # M,K,N
```

### 修改文件（注册）

| 文件 | 修改内容 |
|------|---------|
| `utils/info.h` | 1) `CocCommType` 枚举末尾（`TYPE_NUM` 之前）加 `<OP_NAME>_UDMA`；2) `CommTypeMap` 加 `{"<short>_udma", CocCommType::<OP_NAME>_UDMA}`；3) `CommTypeOpNameMap` 加 `{<OP_NAME>_UDMA, "<OpName>Udma"}` |
| `examples/CMakeLists.txt` | `foreach(EXAMPLE ...)` 列表末尾加 `<op_name>_udma` |

---

## 决策流程

```mermaid
graph TD
    START[用户: 把 X 算子换成 UDMA] --> READ[阅读原 Kernel AIV]
    READ --> DIR{通信方向?}

    DIR -->|Put: 本卡GM→远端SHMEM| MODEA[模式 A: 先通信后计算]
    DIR -->|Get: 远端SHMEM→本卡GM| MODEB[模式 B: 先计算后通信]

    MODEA --> CHECK[阅读 scheduler 的 RemapperSrc<br>确认源地址映射逻辑]
    CHECK --> A1
    A1[A1: 新建 _with_udma.hpp<br>新增 BlockLocalComm + BlockRemoteComm<br>Params 加 totalM 字段] --> A1B
    A1B[坑1: BlockLocalCommParams 取自 MTE 版<br>坑2: totalM 从 gemmShape.m() 传入]
    A1B --> AIV[AIV 改造: 双 subcore 分离]
    AIV -->     AIVB[坑3: offsetDst 用 DistMatrixCoord<br>坑4: 核对完成计数<br>坑5: 按通信语义选协议<br>坑6: 源地址按 EP 组计算]
    AIVB --> A2[A2: device.h 双 CommBlock]
    A2 --> A3[A3-A4: host.h + main.cpp]

    MODEB --> B0{AIC 结果在 shmem 连续?}
    B0 -->|否| B1A[B1: 改造 AIC 写入策略]
    B0 -->|是| B1B[B1: 直接复用 AIC]
    B1A --> B2[B2: AIV 改 UDMA GET]
    B1B --> B2
    B2 --> B3[B3: device.h 单 UDMA Comm]
    B3 --> B4[B3-B4: host.h + main.cpp]

    A3 --> REG[注册: info.h + CMakeLists.txt]
    B4 --> REG
    REG --> DONE[完成]
```

## 检查清单

### Kernel 检查
- [ ] 新 Kernel 类名加 `WithUdma` 后缀
- [ ] Include guard 命名正确
- [ ] 模板参数：`BlockLocalComm_`（MTE）+ `BlockRemoteComm_`（UDMA）
- [ ] **坑1**：`BlockLocalCommParams` 取自 `typename BlockLocalComm::Params`（非 Remote）
- [ ] **坑2**：Params 新增 `uint32_t totalM`，ToUnderlyingArguments 传入 `args.gemmShape.m()`
- [ ] **坑3**：UDMA offsetDst 用 `DistMatrixCoord{0, 0, rankIdx}`（非 `MatrixCoord`）
- [ ] **坑4**：按实际提交和完成粒度核算每个 peer 的计数
- [ ] **坑5**：选择与全组、按块或分层协议匹配的封装
- [ ] AIC 发布、队列排空、读者归还与下一代等待逐一配对
- [ ] Subcore 0：保留原版 scheduler 循环，只处理 `dstRankIdx == rankIdx`（MTE）
- [ ] Subcore 1：检查按 rank 映射是否覆盖每个 peer，整窗发送前检查连续性
- [ ] UDMA shape 重新计算：`{actualCommM, K}`（整轮，非 per-block）
- [ ] UDMA CommBlock 使用 resource 构造：`BlockRemoteComm blockRemoteCopy(resource);`
- [ ] MTE CommBlock 有参构造：`BlockLocalComm blockLocalCopy(resource, params.blockCommParams);`
- [ ] `InitBlockLoop()`/`FinalizeBlockLoop()` 只对 MTE 版调用
- [ ] **坑6**：UDMA 源地址按远端 rank 的 EP 组计算（`scheduler.inputSplitList/inputOffsetList`），shape 用 `actualTokens` 非固定 `commShapeM`

### device.h 检查
- [ ] `TileLocalCopy` 用 `CopyTransport::Mte`，`TileUdmaCopy` 用 `CopyTransport::Udma`
- [ ] `BlockLocalComm` 用 `AtlasCommRemoteCopy`（6 模板参数含 void + TileScheduler）
- [ ] `BlockRemoteComm` 用 `AtlasCommUdmaRemoteCopy`（4 模板参数，无 void + TileScheduler）
- [ ] Kernel 模板参数顺序与声明一致

### main.cpp 检查
- [ ] `attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA`
- [ ] `shmem_malloc(SHMEM_BUFF_BYTES)` 分配 symmetric
- [ ] `OperatorRegistry::CreateOperator` 名称与 `REGISTER_OPERATOR` 一致

### 注册检查
- [ ] `info.h`：`CocCommType` 枚举新增项（`TYPE_NUM` 之前）
- [ ] `CommTypeMap` 新增映射
- [ ] `CommTypeOpNameMap` 新增映射，字符串与 `REGISTER_OPERATOR` 一致
- [ ] `examples/CMakeLists.txt` 的 `foreach(EXAMPLE ...)` 已添加

### 脚本检查
- [ ] `CMakeLists.txt`：`CATLASS_ARCH=3510`
- [ ] `build.sh`：`-soc_type Ascend950` + `-DCATLASS_BISHENG_ARCH=a5`
- [ ] `run.sh`：source `set_env.sh`，gen_data → 多rank → verify

## 输出

生成完整的 UDMA 版 Kernel hpp + Example 目录 + info.h/CMakeLists 注册修改。确保：
- 原 MTE 版算子文件**不被修改**
- 新 UDMA 版算子语义与原版完全一致（golden 数据可复用）
- 所有命名遵循 `snake_case` 文件 + `PascalCase` 类名规范

> [!WARNING]
> **不要修改原算子的 Kernel / Example 文件**。UDMA 版本必须是独立新文件，与原版并行共存。

> [!WARNING]
> **不要自动更新 `operator_index.md` 知识库**。UDMA 替换完成后，必须询问用户是否更新索引。用户通常希望在编译运行验证通过后再将新算子添加到知识库中。
