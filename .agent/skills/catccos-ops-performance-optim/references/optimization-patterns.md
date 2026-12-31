# SHMEM 通信优化模式

本页给出可在 CATCCOS 内复现的通信、流水线、同步与分核实验。先核对目标设备与[引擎完成语义](../../catccos-ops-code-gen/references/shmem.md)，再用[逐 rank 采集](../../catccos-ops-performance-eval/references/profiling.md)验证收益。

**生成代码前先映射到 [CATCCOS 封装](../../catccos-ops-code-gen/references/shmem.md#先选仓内封装)。** 下文 PUT、GET、progress、ready 和 quiet 表示操作语义。搬运优先改现有调度和 CommBlock 配置。进度协议先查 TilePeerProgress，分层完成先查 TileHierarchicalReady。Python CATLASS 先查公共 Block/Tile 和目标算子的通信函数。只选当前特化和实际设备支持的引擎及接口。

## 1 通信

### 1.1 对称堆填充与拉取并行

**适用**：AGMM 等需先将普通 GM 数据拷入对称区（staging）再供远端 `GET` 的场景；若生产者已直写对称区，直接跳过 staging。

**思路**：按 §5.1 将 AIV 分为发送组与接收组——发送组按 chunk 填充并发布连续完成前缀，接收组轮询进度并即时拉取，避免等整批 staging 完成后才启动计算。

```text
sender g:
  for k in [0, chunks[g]):
    copy local input[g,k] -> symmetric[g,k] (valid length)
    wait until visible to remote readers
    publish progress[g] = magic + k + 1
receiver (for peer p):
  while any assigned g has fetched[p,g] < chunks[p,g]:
    poll unfinished g on p, validate epoch and clamp by chunks[p,g]
    fetch [fetched[p,g], ready) in order, wait for completion
    publish completed tiles to AIC and advance fetched[p,g]
```

**约束与验收**：
- 跨来源拼成同一计算块时，仅最后一份到达后发 `ready`；多读者共享同一槽时，须收齐全量归还后再复用；环形窗口须逐槽防覆盖。
- 回归尾块、空分片、单来源迟到与连续调用；对比“首块入堆 / 首笔 GET / AIC 起算”三处时间，评估轮询与分核带来的稳态开销。

### 1.1b 大消息 AllToAllV 消除双拷贝

**适用**：`普通 GM → 本地对称区 → PUT 到远端` 存在多余中转的大消息变长分发（参考 [950 AllToAllV → GMM](../../../../include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp)；若已直达则跳过）。

1. **偏移计算**：`S[p,d]` 为源 `p` 发往目的 `d` 的长度；发送偏移按行累加、接收偏移按列累加，按 token 宽度换算并提前对齐接收端偏移。
2. **直发去中转**：引擎支持普通 GM 作源时，直接 `PUT` 到目标对称接收区，`self` 段本地复制。采用半核收发时，发送组排空引擎后经跨 PE barrier 会合，接收组再读取。
3. **验证口径**：按 payload 比较本地中转字节、提交次数和端到端带宽；覆盖零长度、单目的集中和尾段非对齐。

### 1.2 按消息与拓扑选择引擎

先确认每条边的可达性、单请求字节与完成语义；以 **约 2 MiB** 为扫描中心（试 1 / 2 / 4 MiB），不硬编码阈值分支。

| 场景 | 候选引擎 | 前提与约束 |
|---|---|---|
| 机内直连 · 小消息 | `MTE GET/PUT` | 支持目标 dtype、地址空间及所需 atomic |
| 机内直连 · 大消息 | `SDMA`（950 亦可试 `UDMA`） | 先与 MTE 对照；计入控制区与对齐开销（如部分 SDMA 实现需 64 B UB 控制区） |
| 跨节点 / 直连不可达 | `RDMA / RoCE`（部分支持跨节点 UDMA 的机型亦可选 `UDMA`） | 核对目标机型跨节点能力、HCA/路由/QP 与 `quiet`；避免同目的 RMA 与 AMO 无序竞争，控制信号显式保序 |
| 混合拓扑 | 机内 `MTE/UDMA` + 跨域 `RDMA/UDMA` | 分域管理完成；Python CATLASS 参考 [按 peer 推送的数据归属模式](../../catccos-ops-code-gen/references/python-catlass.md#11-先写清数据归属公式) |

### 1.3 选择 chunk

- **容量上限**：`单槽上限 = min(接口单次上限, floor((可用 UB − 其他常驻量) / 在途槽数))`，按物理行距、控制 scratch 和累加区修正后向下对齐。例如净剩 `192 KiB` 且为双槽时，每槽最多 `96 KiB`（不可两槽各按满容量分配）。
- **调参方向**：
  - 提交过于密集（如 `< 16 KiB`）→ **增大** chunk；
  - 首块等待过长、尾波拖尾或丧失交叠 → **缩小** chunk。
- 在合法区间内扫描多档（如 `16 / 32 / 64 / 96 KiB`），记录首块等待、请求总数、尾长与稳态间隔。

### 1.4 非连续搬运

- **优先用 stride**：先核对现有 Block/Tile 是否支持行距描述（`repeat / length / src_ld / dst_ld` 及单位）。
- **不支持时打包传输**：在源端 `local pack` 成连续块后批量 `PUT`（或先 pack 到对称区再由远端 `GET`）；将 `pack`、索引、同步与 `unpack` 全部计入总耗时。
- **合并与校验**：多段合并须满足同 `peer`、同发布条件且不跨槽越界；用例给每行填不同标记，并在 `padding` 放哨兵值以抓跳行或越界。

## 2 流水与缓冲

### 2.1 UB ping-pong

参考 SHMEM `kv_shuffle` 与 [Python CATLASS UB 双槽与事件对管理](../../catccos-ops-code-gen/references/python-catlass.md#52-ub-双槽与事件对管理)。将可用 UB 对半划为两个对齐槽位（如各 `32 KiB`），每槽分配独立事件编号并区分方向。

```text
prime available[0], available[1]
for k in chunks:
    s = k % 2
    wait available[s]                    # MTE3 → MTE2
    load valid[k] into UB[s]
    signal loaded[s] and wait loaded[s]  # MTE2 → MTE3
    store valid[k] from UB[s]
    signal available[s] on store completion
drain available[0], available[1]
```

- MTE 接口内部已处理 `loaded` 时不要重复发事件；下一级为 Vector 时改用 `MTE2→V`、`V→MTE3` 配对。
- 首轮跳过 `wait` 的实现仅排空实际提交过的槽；用 `0 / 1 / 2 / 3` 个 chunk 与奇数尾块核对 `set/wait` 数量。

### 2.2 通信和计算重叠

- **通信先 → 计算**（如 AGMM）：先搬块 0；稳态搬块 `k` 同时算块 `k−1`；最后单独算末块。
- **计算先 → 通信**（如 MMRS）：先算块 0；稳态算块 `k` 同时归约块 `k−1`；最后排空末块归约。
- **理想耗时**：单块计算 `C`、通信 `V` 且均大于 0（`n ≥ 2`）时，理论下界为 `C + V + (n−1) * max(C, V)`。实际交叠须用同组时间线验证，不能拿总时长相减代替。

### 2.3 多级环形流水

双槽仍卡在等旧槽归还、且片上/对称区容量充足时，可试 `S = 3` 或 `4`：
- 生产第 `j` 块写槽 `s = j % S`（仅 `j ≥ S` 时等 `j−S` 归还）；消费完 `j` 仅在 `j+S < N` 时通知复用（或全部发布后统一排空）。
- **不可只改 `STAGES`**：需逐层同步更新 L1→L0A/B、L0C→FIX、UB 与对称区槽数，清理写死的 `1−s`、按位与、两套 flag、编译期分配及 host workspace。
- 用 `N = S−1 / S / S+1 / 2S+1` 回归，并关注新增缓冲是否挤压 tile 尺寸。

## 3 同步

### 3.1 从全组 barrier 缩到点对点

- 先画依赖图，确认原 barrier 是否还承担核内会合、完成或槽位复用保护；**仅当消费者可枚举时**，才改为生产者 `signal` → 消费者 `wait`（匹配代号）→ 最后读者 `ack`。
- 优先复用现成封装：C++ 查 `TilePeerProgress`（`AddBlock/ExpectBlocks`、`FinishRound/ExpectRound`、`WaitTotal`）与 `Notify/WaitAll`；Python CATLASS 查 [分层通知实现](../../../../python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py)。
- 逐项核对空分片、慢读者与跨次调用；仍存在全组依赖的同步点必须保留。

### 3.2 逐块通知和代号

**为什么需要“代号（`epoch`）”**：如果只写一个递增的完成块数，上一轮残留的信号可能把新一轮的等待误唤醒。把轮次编号 `epoch` 塞进高位、低 `b` 位存本轮已完成块数，就能在跨轮次复用同一个 flag 槽时避免误判。

先判断 `TilePeerProgress` 是否能表达所需进度（注意：累计完成的块数不保证前缀连续）。自定义协议时遵循以下检查要点：

- **控制区与数据区对齐**：例如 `flag_offset = g * SYNC_FLAG_INTERVAL`（如 16 个 `int32` 即 64 B），先按字节算完控制区再对齐数据起点。
- **高位比对 + 区间消费**：令 `magic = epoch << b`，读取时先比高位 `epoch` 是否匹配，再验证 `fetched < flag - magic <= total`。例如 `b=10` 时低位最多表示 `1023`，第 `1024` 块会向高位进位，因此必须扩位或提前分代并确认旧读者已退出。
- **跨调用与跳号处理**：跨调用清理须全组排空；若块 0、2 完成而块 1 未完成，只能发布前缀 `1` 或改用独立位图。计数一次跳多格时要消费整个新增区间，不要只等“相等”而漏过更新。

### 3.3 合并阶段

| 原路径 | 目标路径 | 必须保留的依赖 |
|---|---|---|
| RS 后接 AG | 同一设备入口分段执行 | shard 完整归约后才能对外公开 |
| 整批 staging 后 fetch | §1.1 按块流水 | 目标数据可见与源槽归还 |
| GEMM 写临时区再启通信 | FIX 直写对称窗口，同 kernel 的 AIV 做通信尾处理 | 本地初值、远端发布、`cast` 与非线性位置不变 |

用任务表核对 launch 次数，用端到端调用验证收益；单 kernel 约束下额外 kernel 仅作诊断对照。

## 4 内存

### 4.1 消除 GM 中转

- **做法**：原路径为 `远端 → 临时 GM → UB → Vector` 且引擎支持 `GM → UB` 的 MTE `GET` 时，直接拉入 UB 边取边归约，最后一次写回（有效量 `B` 可省 `2B` 读写）。
- **限制**：`UDMA / RDMA` 等仅支持 `GM → GM` 的路径不适用；先用单来源核对目的地址，再用多来源验证精度与累加顺序。

### 4.2 基址与行距对齐

- 按硬件最低要求比较 `32 B / 512 B` 等对齐候选，逐项核查 `base + header + stage * stride + peer_offset + row * ld * sizeof(T)`。
- **常见坑**：`512 B` 对齐的基址后接 `64 B` 信号头，数据区即失去 `512 B` 对齐——头区与每槽跨度须分别取整，且所有 rank 按同一规则分配。

### 4.3 合并小请求

- 相邻同 `peer` 的碎片请求（如 `8 × 2 KiB`）可试合并为 `1 × 16 KiB`，对比逐段直发、紧凑打包与补齐传输。
- 补齐须确保两端有合法容量，且 **padding 不计入有效带宽或参与归约**；若凑整拖慢首块，可保留首块短发、稳态合并。

### 4.4 融合 UB 中间结果

- 将 `GET → 归约 → scale → cast → store` 的中间结果留在 UB，复用生命周期不重叠的暂存区。
- 确认数学顺序（如先归约后 scale）不变且累加区不被下一槽覆盖；权衡省下的 GM 读写与 UB 增大带来的分块增多或 `p95` 变差。

## 5 分核

### 5.1 收发分组

- 将实际可搬运的 AIV 核数 `W` 约按一半发送、一半接收划分（混合核中仅参与握手的 sub-block 不计入 `W`）。
- 按 §1.1 观察发送最后发布时间、接收空等与尾部完成，再微调比例；小消息或单块保留全员协作对照。

### 5.2 消除单个 AIV 串行遍历 peer

先排查代码（C++ 看 `commScheduler.Begin(commIdx)` 与 CommBlock 的 `wait`；Python CATLASS 看 `comm_swizzle`、`block_comm`）并绘制 `(核, 轮, peer, 提交, 完成, 下次提交)` 时间线。**有循环不等于串行**；确认“下一 peer 必须等上一笔完成”且链路有并发空间后，再二选一改造：

**方案 A：按来源分组并行拉取**
- 令 `P` 为远端来源数（已写 self 时不含本卡）；当 `W ≥ P` 且 `W % P == 0` 时，每组 `G = W / P` 核，worker `w` 映射为 `(p = w // G, lane = w % G)`，按 §5.5 将输出块切为 `G` 段。

```text
for each worker (p, lane) in parallel:
    GET source[peers[p], owner_shard, lane_range] into scratch[p,lane_range]
    wait for the copy and publish local_done[p,lane]
for each unique reducer lane:
    wait for local_done[all sources,lane]
    acc = self_contribution[lane_range]
    for p in deterministic order: acc += scratch[p,lane_range]
    store once and release scratch after the final read
```

- 跨核 `scratch` 须使用可跨核访问的存储（不可用他核私有 UB），按每槽 `P × 块长 × 元素字节` 计容；示例：`R=4, 目标=1, W=6` 时，3 个来源各占 2 核，长度 `11` 切为 `[0,6)` 与 `[6,11)`，仅 2 个归约核写最终输出。改用 atomic 替代暂存时须重验热点冲突与确定性。

**方案 B：发送方推送、接收方本地汇总**
- **适用**：核数不足以按来源分组，或并发 `GET` 拥塞时。
- owner 为每个来源预留独立对称槽 `[stage, src, chunk]`；发送核等旧槽 `ack` 后 `PUT` 并发布带代号 `ready`；接收核按输出区间分工，从本地各槽汇总后发 `ack`（**禁止多来源普通 `PUT` 写同一地址**）。

**选型比较**：对比远端并发峰值、本地归约耗时、暂存峰值与最慢卡；`R` 大且对称堆紧张时优先试方案 A 分批拉取或 §5.3。

### 5.3 分层规约

- 可从 4 卡两两归约起步；8 卡可先在偶数 owner `(0,1)/(2,3)/(4,5)/(6,7)` 生成局部和，再由 4 个 owner 做 RS。
- **保留原 8 卡输出归属**时，每个 owner 取得对应两片后须转交另一片（不可在 4 个 owner 算完即结束）；非 owner 仍须参加匹配的全组同步。核算中间区、额外 barrier、转交流量与精度。

### 5.4 动态核数

- 纯通信可在约 `2 MiB` 上下对比 `8 核`、`2R 核` 及按有效 chunk 数选核，并裁剪到硬件可行范围。
- 混合核先确认 launch block 数代表 AIC 还是 AIV；Python CATLASS 算子需同时满足对应整除与分工约束（如 `(aic_count * comm_interval) % R == 0`、`comm_data_split * comm_npu_split ≤ aic_count`）并重算 workspace。

### 5.5 负载均衡

- `T` 个不可再分任务分给 `W > 0` 个核：令 `q, r = divmod(T, W)`，第 `w` 核负责长度 `q + (w < r)`、起点 `w * q + min(w, r)`（如 `T=10, W=4` 分配为 `3, 3, 2, 2`）。
- 变长 expert 先按字节前缀和分配再映射回 `(peer, token, scale)`；`T < W` 时空核跳过计算但保留同步。

### 5.6 尾块合并

- 标准块 `B`、尾长 `t`：仅当 `0 < t ≪ B` 且 `B + t` 不超槽容量与单次上限时才并入前块；上限恰为 `B` 时可将最后两块均分，相差大则单独传有效长度。
l- 回归 `0 / 1 / B−1 / B / B+1 / 2B+1`，重算通知总数、步长、末槽释放与两端尾长。

## 6 通信瓶颈的优先级

按原文顺序检查。以实际最慢段筛选，先跳过没有证据或目标不支持的项。此表不规定要执行七轮，轮次仍按 Phase 0。

| 顺序 | 方案 | 需要验证的变化 | 主要风险 |
|---|---|---|---|
| 1 | §5.2 拆 peer 串行链，必要时 §5.3 | 不同 peer 的在途区间交叠 | 归约遗漏、额外暂存 |
| 2 | §1.1、§5.1 分核覆盖 staging | 第一笔 GET 提前 | 轮询与覆盖 |
| 3 | §2.1 双缓冲，再看 §2.2、§2.3 | 同槽等待缩短 | 容量与事件耗尽 |
| 4 | §3.1、§3.2 缩小会合范围 | 慢 peer 对无关消费者影响降低 | 旧代误唤醒、死锁 |
| 5 | §1.2、§1.3 引擎和粒度 | 有效字节相同，传输时间降低 | 路由与队列限制 |
| 6 | §5.4、§5.5 动态分核与均衡 | 最后一波和 p95 缩短 | 边界形状退化 |
| 7 | §4 对齐和减少中转 | GM 读写减少或有效吞吐增加 | padding、越界与额外容量 |

每轮按 [实验记录](optimization.md#轮内试验与最终选择) 保存候选编号、证据、预期、代价、正确性和实际收益。以本机实测和任务约定的阈值验收。
