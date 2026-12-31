# CATCCOS 通信封装、完成语义与归约

先读 [分核与槽位设计](../../catccos-ops-design/references/scheduling.md)，再按 [Ascend C](ascendc.md) 或 [Python CATLASS](python-catlass.md) 实现。以下接口名用于定位。以本次编译选中的 SHMEM 版本、运行库和设备后端为准。源码仓、实际安装、编译期 bitcode 可能来自不同版本。

## 先选仓内封装

生成新算子先从相近 example 的 device 头查实例化类型，再追 kernel、Block、Tile 和后端实现。每条通信边记录 `路线 | 上层调用 | 实际特化 | 本地/远端操作数 | 谁排空 | 谁发布和归还`。保留现有算子的后端注入方式。下文提及的 SHMEM 机制用来核实依赖和完成语义，不能从原语名直接生成算子调用。

| 需求 | 新代码优先复用 | 适用边界 |
|---|---|---|
| rank、对称基址、全组同步 | [Arch::ShmemComm](../../../../include/catccos/arch/shmem_comm.hpp) 的 Init、GetRankIdx、GetRankSize、GetPeerMem、CrossRankSync | 可选后端模板沿用 CommBackend。已有 params.rankIdx/rankSize 时直接使用，不重复查。该类只有设备侧接口，不负责 host 初始化、数据搬运或等待所有队列 |
| 一般远端搬运 | [Comm::Block::CommBlock](../../../../include/catccos/comm/block/comm_block_remote_copy.hpp) 配 [TileRemoteCopy](../../../../include/catccos/comm/tile/tile_remote_copy.hpp) | 在 device 头绑定 DispatchPolicy、CopyDirect 和 CopyTransport。kernel 用块级入口，已有 Block 内才选择匹配的 Tile |
| 本地或分段拷贝 | [local copy](../../../../include/catccos/comm/block/comm_block_local_copy.hpp)、[remote chunk copy](../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp) | 核对具体特化是否需要 peer、布局和有效尾块。GM↔UB 先查 [GET tile](../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp) 与 [PUT tile](../../../../include/catccos/comm/tile/tile_remote_copy_local_ub_to_shmem.hpp) |
| 按块或按轮进度 | [TilePeerProgress](../../../../include/catccos/comm/tile/tile_peer_progress.hpp) | 适用于约定的计数或轮次协议。不能直接代表任意乱序 chunk 位图 |
| 分层网络与到达通知 | [hierarchical CommBlock](../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp) 和 [TileHierarchicalReady](../../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp) | 区分提交和完成，统一核对 transport、QP 数、epoch 与 scratch |
| 自管同步区的 RDMA 协议 | [Arch::CrossRankSync](../../../../include/catccos/arch/cross_rank_sync.hpp) 和同文件的 SetRankFlag、CheckRankFlag、ResetFlags | 参考 [RDMA AGMM](../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp)。这是带参数的同步区协议，不能和后端同名无参成员互换 |
| 同卡 AIC/AIV 交接 | 仓内同类 kernel 的 Catlass::Arch::CrossCoreSetFlag / CrossCoreWaitFlag | 按生产与消费管线、slot 和代号配对。跨卡通知不能替代本地 FIX 完成 |
| Python CATLASS 通信 | [公共 Block](../../../../python/tla_dist_dsl/examples/common/comm/block/hierarchical_copy.py) 的 put_peer_window、put_mte_block，或 [公共 Tile](../../../../python/tla_dist_dsl/examples/common/comm/tile/remote_copy.py) 的 put_peer_tile、quiet_peer、put_mte_tile | 分层通知复用 [notify_peer / wait_all](../../../../python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py)。MMRS GET+ADD 沿用 block_comm 中的 tla_dist.get_nbi，不能硬套 PUT helper |

### 示例一　同一 AGMM 的两种地址传递方式

从 [950 可选后端实例](../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/ascend950_allgather_matmul_shmem_device.h) 追到 [AIV 分支](../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp)。以下片段只展示该例 SHMEM 分支的调用约定，变量由外围调度器和资源对象提供。

```cpp
CommBackend commBackend;
commBackend.Init(params.backendParams);
auto rankIdx = commBackend.GetRankIdx();
auto rankSize = commBackend.GetRankSize();
auto symmetricBase = commBackend.GetPeerMem();
```

- RemoteCopy 路径以本地对称基址构造目标视图，调用 `allGather(gmBlockSrc, layoutBlockSrc, gmBlockDst, layoutBlockDst, actualCommBlockShape, remoteRankIdx)`。从 Block 下沉到 Tile 时内部可能改成目的在前，不能照搬 Tile 参数顺序。
- LocalCopy 特化按该例先用 `commBackend.GetPeerMem(remoteRankIdx)` 取得可直接访问的目标基址，再调用五参数版本。不要在六参数路径先解析远端地址再传一次 peer。只有确认该后端和调度允许映射访问时才采用五参数路径。
- 该例全组会合调用 `commBackend.CrossRankSync()`，在数据分支之外执行。后端模板的其他分支按自身 Init、AllGather 和 Finalize 契约执行。避免在通用模板里硬编码 SHMEM 类型或在数据核分支内独自执行全组同步。

### 示例二　按块发布和按轮归还

1. [950 AllToAllV → GMM](../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp) 参考 PUT 路径。先按 PeerProgress::SLOT_COUNT 与 SLOT_BYTES 留空间，指定同步核在初始化会合前 Reset。匹配原路径对 PUT 的保序要求后执行 AddBlock(peer)，消费侧按同一调度求真实块数，再 ExpectBlocks(peer, blocks) 和 WaitTotal()。
2. [GMM → AllToAllV](../../../../include/catccos/dgemm/kernel/grouped_matmul_alltoallv_tla.hpp) 参考 GET 路径。同一来源由约定的唯一 AIV 在整轮读取完成后 FinishRound(srcRankIdx, commIdx+1)，复用前对每个参与 peer 调 ExpectRound，遍历结束调用 WaitTotal。不要对每片都发一次整轮完成。
3. LocalPublish 在 Expect 阶段逐 peer 观察，RemoteAtomic 在 Expect 阶段累计预期量，最后 WaitTotal 才等待总数。复用进度对象跨轮维护的累计值，防止下一轮贡献提前满足本轮。两种模式都不能省去生产者负责的完成或保序操作。
4. 对 [950 量化 MM 到 AllToAll](../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp) 这类分层协议，用 Ready::GetWorkspaceSize 核算空间，按实际提交队列调用 Notify，由每 rank 一个协调者按递增 epoch 调 WaitAll。UDMA 通知路径内部处理 payload QP 与通知 QP。单 QP RDMA 使用 immutableEpoch 的快速路径由调用方排空，不能在完成前重写源。

### 何时保留底层调用

- 原生 host 的初始化、对称申请和退出沿用目标 main.cpp。Torch 复用共享运行时，Python CATLASS 新入口优先复用 [common.shmem_utils](python-catlass.md#组织一次分布式执行) 的初始化和路由校验，张量分配与退出按 host 入口管理。诊断构建中的 profiler 导出不属于 kernel 数据面。
- 某个特化明确把完成责任交给调用方，且没有等价上层完成接口时，只保留该完成步骤。普通 UDMA 是一个例子。不能用全组 barrier 代替队列排空，也不要在已完成的 Tile 外再加一次全局 quiet。
- 新能力先核实本仓可复用组件。若确有缺口，优先在相应 Arch、Block、Tile 或 Python CATLASS 公共 helper 内补齐，在设计中列出缺口、适用范围、依赖版本和测试。既有原生 kernel 的必要底层调用按原契约维护，不因统一风格改变同步范围。

## 初始化和资源所有权

| 资源 | 谁创建 | 使用前检查 | 最晚释放点 |
|---|---|---|---|
| 设备、上下文、流 | native 主程序或框架 | 全局 rank、本机编号、可见卡映射一一对应。先设置设备再分配 | 排空最后一个消费者后，由创建者销毁 |
| 通信域 | 所有参与进程 | 同一 world、rank 不重号、统一 bootstrap 参数。UID 由一个 rank 生成并在控制组广播 | 所有对称对象释放后 finalize |
| 对称区和信号 | 各 PE 按同一序列申请 | 顺序、大小、对齐和用途一致，申请失败时全组退出当前批次 | 远端最后一次读写完成后按匹配的释放协议处理 |
| 普通 GM、输出和临时区 | 本地调用者或算子 | 哪些输入要先 staging，是否允许别名、是否需要每次清零 | 最后一次本地使用完成后，异步框架保留引用 |
| UB / 事件 / QP | 设备路径 | 每个在途槽所需字节、地址、事件编号、pipe 方向和队列 | 对应操作完成后再换槽或复用 |

C++ 入口校验 argc、rank、端口、维度和字节乘法后再初始化。检查每个 ACL/SHMEM 返回值和分配指针。初始化未成功时不能继续 malloc、barrier、launch。异常路径保留第一个错误和资源建立进度，避免一个 rank 独自进入其他 rank 已跳过的集合操作。Python CATLASS 或 Torch 接入沿用已有上下文和控制组。不要在库函数中 reset 框架设备。

## 从地址推导 GET 和 PUT

- GET：目标是本地缓冲，源是指定 PE 的对称对象。给出本地同构对象及偏移，由公开接口解析 peer。远端发布后才可读，远端生产者要等本轮所有读取结束再覆盖。
- PUT：源是本地数据，目的在目标 PE 对称区。先证明每段有唯一写者或可用的原子语义。写完并满足可见性后才能通知接收方。源可复用、目标可读取是两个需要分别核对的条件。
- 例如 rank 0 为 rank 1 准备 16 个 FP32 值，rank 1 拉取时 pe=0，远端偏移选给目标 1 的槽。改为 rank 0 推送则 pe=1，目的偏移通常选来源 0 的收件区。沿用原偏移会写到另一来源的位置。
- 对二维尾块，按物理 stride 计算起点，最后元素索引为 `base+(rows-1)*ld+cols-1`。先分支处理零行零列。核实 typed 接口传元素数、mem 接口传字节数，stride 的单位逐接口核对。行尾 padding 不属于 payload。仅当两端连续且不跨槽才合并。
- 按上述封装决定寻址责任。普通本地拷贝和已解析的对端窗口须区分，不能自行构造远端物理地址。

为每条边分别记录本地和远端指针是否来自对称分配。MTE、SDMA 或 UDMA 的候选路径是 kernel 内直接从本地 GM PUT 到对称区，或 GET 到本地 GM。采用 RDMA staging 时使用两端对称缓冲，在 launch 前完成必要的输入 staging，输出需要再复制时也计入 e2e。按实际 CATCCOS 后端、内存注册和 Python CATLASS 要求核实，区分本地端限制与远端寻址。若用户指定融合边界不允许附加搬运，先报告能力缺口。

检查新算子的直接依赖，不能访问 SHMEM 私有状态。封装内部使用的 SDK 符号不能作为算子绕过封装的依据。

## 搬运完成后才能发布

| 路径 | 需要验证的完成动作 | 常见遗漏 |
|---|---|---|
| MTE 分段 GM↔UB↔GM | MTE2 装入后允许 MTE3 消费，MTE3 写完后才允许覆盖 UB。在所选 MTE Block 支持时配对调用 InitBlockLoop 和 FinalizeBlockLoop，核实其实际排空范围 | 只等装入便重新写 UB，或只 drain 最后使用的槽 |
| UDMA GM→GM | 按提交过的 peer 和 QP 排空，默认队列查 `aclshmemx_udma_quiet`，Python CATLASS 查 `quiet(pe,params)` | 仅等待最后一个 peer，提前复用控制 scratch 或消费数据 |
| RDMA/RoCE | 普通 RDMA Tile 核实是否已等待。分层 Block 默认 RdmaCompletion::Wait，Deferred 时由调用方调用 QuietRdma(peer, qpNum) | 把机内同步或 QP 0 完成扩大到所有队列 |
| SDMA 或多引擎 | 仅用于已验证支持的路径。先验证后端存在，逐路径核实 handle 与完成责任 | 混用引擎的完成接口，把拷贝能力当作批量加法能力 |

`fence` 解决规定范围内的顺序，`quiet` 解决指定请求完成，跨核 flag 连接本地生产者和消费者，跨 PE 的 sync 解决参与者会合。具体 barrier 是否附带完成保证以所选版本为准。不要假定 `sync_all` 会补齐所有 NBI。用到 team 时记录 world PE 与组内编号的转换，非成员和空数据成员分开处理。

### 两种可推演的协议

**推送加通知**。每个接收者为每个来源、槽设置独立 ready。发布者等待旧代 ack，提交 PUT，按分层协议用 Notify 和 WaitAll 或相应的 Python CATLASS helper 完成通知和等待，消费结束后按协议归还槽。若使用 ADD 计数，需证明每来源仅贡献一次、目标计数可达、复位与下一轮没有竞争。

**拉取加本地计算**。所有源先完成本槽写入并发布。消费者收到相应 ready 才 GET，等待所需数据到达后计算或累加。所有读者完成后再释放源槽。可先用全组两次会合验证，后续根据依赖改为指定 peer 通知。空分片双方按同一规则跳过或发送空完成标记。

例如双槽连续发射，第一批 3 轮，第二批首轮再次用槽 0。若每批均用 1 表示就绪，上一批遗留的值可能直接满足本轮等待。可在全组排空后统一重置，或用跨批递增序号并处理回绕。每个信号记录 `地址、初值、发者、收者、比较式、代号、复位点`。

## 多来源归约的三种写法

1. **目的独占**。单核串行读完所有来源，在 UB 累加，再一次覆盖输出。适合 atomic 不支持、需要固定顺序或带复杂后处理的情况。代价是 UB、显式加法和较少的并行度。
2. **批量 MTE ADD**。以 [MMRS 实现](ascendc.md#一个典型的多来源归约) 为例，先让 AIC 写 self，AIV 跳过 self，等本地写完且远端发布后再 ADD。进入 atomic 范围前排除无关 store，最后一笔完成后恢复普通写模式。Python CATLASS 的 atomic_mode 随请求指定，检查 lowering 中是否复位。
3. **分来源暂存再归约**。每个来源独占一块 staging，等所有块完成后由唯一写者按顺序归约。对于只搬运的后端，可分 chunk、交错拉取下一块与本地向量加法。先核算 R 倍暂存和额外读写。单 kernel 约束下所有阶段仍在同一融合入口内完成。

标量 atomic 用于受支持的控制量或小更新。核实类型、对齐、远端能力、同步或异步返回语义。并发写同一目标时，普通 PUT 会覆盖，标量接口不能直接替代矩阵批量 ADD。若数学上 `Y=beta*Y0+sum(Xp)`，初值只能引入一次。用 R=3、Y0=5、beta=1、各来源 1/2/4 手算预期 12，目标 1 重复 self 得 14，漏 self 得 10。另跑一次全零来源检查是否残留旧值。

### 区分标量原子、批量原子和本地归约

- 标量控制字经 UB 暂存时验证 Scalar→MTE3 依赖。若公开 helper 已做 SetFlag/WaitFlag 和状态管理，不在外层重复操作。UDMA、RoCE 异步更新按实际发起 PE 和队列完成后再读结果。对同一地址混合普通写与原子更新须有明确先后关系。
- 批量 MTE 以有效 tile 为单位。写 self 时关闭 atomic，等待本地初值可见后再进入 ADD，所有已提交槽的 MTE3 完成后才 SetAtomicNone。下一笔普通写用独立哨兵验证模式已复位。硬件不支持时不能用并发覆盖写模拟。
- 只搬运的 SDMA 路径可按输出 chunk 分给不同核，每核串行拉取不同来源至独占临时片段，逐次等待完成并用 Vector 加到本地累加区。交错下一片加载与当前片计算时分开缓冲，最终只由唯一所有者写回。检查所有 PE 的尾长度和累加顺序。

## 交付自检

沿真实调用路径核对 host 参数顺序、模板实例、kernel 入口、编译目标与脚本返回码。将临时调试开关封装在明确条件下。README 写清公式和分片、可用设备与依赖、限制、构建目录、单 rank 参数与多 rank 启动、造数/验值命令、性能边界、典型失败定位。注明哪些命令会重写输出。提供同一组可复现参数，测试与参考计算不进入交付数据面。
