# 同步机制

[English](../../en/design/synchronization.md)

[通算融合设计](README.md) · [双缓冲流水](pipeline.md)

先确定下一步需要读哪块数据，再确定哪些核或卡需要等待。同一张卡上的核已经到齐，不能据此判断对端是否收齐了数据。

## 1 同步范围

| 场景 | 等待范围 | 等待条件 |
| --- | --- | --- |
| `PipeBarrier<PIPE_ALL>` | 当前核 | 本核相关流水到达屏障。网络队列需要单独处理。 |
| AIC 和 AIV 交换标记 | 本卡参与的生产核和消费核 | 指定数据块已写入，或指定缓冲槽已经释放。 |
| `CrossCoreBarrier` | 本卡指定核组 | 核组内所有参与核到达这一点，空闲核也要按约定参加。 |
| `qp_quiet(peer, qp)` | 本卡到一个对端的一条队列 | 等待这条队列中此前提交的请求完成。其余队列与其他发送卡需分别处理。 |
| [WaitSource / WaitAll](../api/comm/tile/tile_hierarchical_ready.md) | 本卡接收区 | 指定来源或全部来源已发布本轮完成标记。 |
| [HierarchicalBarrier](../api/comm/kernel/ascend950_hierarchical_barrier.md) | 整个通信组 | 所有卡都已进入这次屏障。 |

## 2 什么时候可以覆盖发送槽

以 [QuantMatmul + AllToAll](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp) 为例。

1. **等空槽。** `slotReleased` 是 AIV 发给配对 AIC 的核间同步信号，类型为 `CrossCoreFlag`。前两轮各取一个槽。后续轮次复用旧槽前，AIC 等待该槽的 `slotReleased`。
2. **等数据。** 每个 AIC 处理完当前目标的计算任务后发布进度。负责这个目标的 AIV 检查对应轮次的生产标记，满足条件后提交 PUT。
3. **释放槽。** 如果后面还要用该槽，UDMA 路径逐 QP 等待。RDMA 路径由搬运块按默认策略等待。`immutableEpoch` 是指向对称内存中常驻 epoch 值的 `__gm__ uint32_t*` 指针，可让单 QP 保序 RDMA 将标记排在数据请求之后。本卡 AIV 会合，再给配对的 AIC 发释放信号。
4. **确认接收。** 最后由各目标对应的 AIV 调用 `Notify`。本卡 AIV 0 调用 `WaitAll` 确认所有来源的分片已到达。

## 3 接收核如何知道数据已经写好

[TileHierarchicalReady](../../../include/catccos/comm/tile/tile_hierarchical_ready.hpp) 将工作区分成三段。每个槽占 64 字节。调用序号 `epoch` 必须从 `1` 开始严格递增，同一次同步的所有卡使用相同值，跨窗口或跨 Kernel 调用不得清零或重置为 `0`。工作区由 `aclshmem_calloc` 清零，传入 `0` 会因 `0 >= 0` 立即误判为已就绪。

| 区域 | 槽数 | 写入和读取方式 |
| --- | --- | --- |
| 接收标记 | RankSize | 来源 i 将标记写到接收卡的第 i 槽，接收核按来源等待。 |
| 发送标记 | RankSize | 本卡按目标准备标记值，供网络队列发送。 |
| 本卡汇总 | 1 | 一个核通过 `WaitAll` 检查所有来源后写入，其他核可调用 `WaitReady` 等待。 |

发送端要保证完成标记不能越过对应的数据。接收端检查的是该来源的 `epoch` 是否已达到目标值。

- **MTE**　通过 `MTE3_S` 事件等本卡写回，再更新本地标记。
- **UDMA**　逐 QP 等数据传输完成，再用 QP0 写标记并等待标记传输完成。
- **RDMA**　默认和多 QP 路径先等待各队列，再经 QP0 写标记。只有 `qpNum == 1` 且提供 `immutableEpoch` 时，才把标记排到同一条有序队列的数据之后。调用方需保持源数据与标记地址有效，并在回收前等待队列完成。

例如卡 1 已收到卡 0 的通知，只能说明卡 0 对应的分片可按约定消费。如果还需要卡 2 的分片，就要等卡 2 的通知或等待本卡汇总。其他卡是否也都收齐，需要另外的同步约定。

## 4 全卡屏障怎样工作

[HierarchicalBarrier](../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp) 中，每卡由编号 0 的执行块参与。每轮向前方 `shift` 张卡发送一次标记，同时等后方同样距离的来源。只有上一轮结束才进入下一轮。

| 4 卡示例 | 卡 0 发送给 | 卡 0 等待谁 | 卡 0 能确认哪些卡已到达 |
| --- | --- | --- | --- |
| `shift = 1` | 卡 1 | 卡 3 | 卡 0 和卡 3。 |
| `shift = 2` | 卡 2 | 卡 2 | 卡 2 已等过卡 1，加上第一轮的卡 0、3，覆盖全部 4 卡。 |

32 卡依次采用 1、2、4、8、16，共 5 轮。这里的轮次是到达标记的交换轮次，与矩阵按行切分出的通信轮次相互独立。
