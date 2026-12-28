# 通算融合设计

[English](../../en/design/README.md)

[文档首页](../../README.md) · [算子清单](../operators.md) · [CATCCOS API 列表](../api/README.md)

## 分层设计

以 AllGather + MatMul 为例，卡 0 先用本卡 A 做矩阵乘，同时接收卡 1 的 A。远端的第一批行到达后，计算核就可以开始处理，通信核继续接收下一批。

| 层级 | 负责什么 | 从哪里读代码 |
| --- | --- | --- |
| Host | 确定输入形状、卡号和通信组，分配数据与对称内存。 | [组装与启动](../operators/implementation_patterns.md) |
| Device | 将启动参数转换为 Kernel 使用的参数，向指定流下发任务。 | [DeviceDGemm](../api/dgemm/device/device_dgemm.md) |
| Kernel | 将全量数据划成多轮，安排计算和通信的先后顺序，管理槽位。 | [AllGather MatMul](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) |
| Block | 给各核分配矩阵块和对端，执行单个计算块或通信块。 | [计算调度](../api/dgemm/block/block_swizzle_allgather.md) · [通信调度](../api/comm/block/comm_block_swizzle.md) |
| Tile | 执行块内的一次搬运或计算。MTE 搬运需要安排核内缓冲区。 | [TileRemoteCopy](../api/comm/tile/tile_remote_copy.md) |
| 基础能力 | 用 CATLASS 描述张量和矩阵乘，用 SHMEM 等后端访问对端内存。 | [通信后端](../api/arch/README.md) · [分布式坐标](../api/dist_coord.md) |

## 设计专题

- [模板选择指南](template_selection.md)　根据输入输出和通信方向找到可以复用的模板。
- [通信方式与分组](transport.md)　从哪张卡读，写到哪张卡，使用什么链路。
- [Swizzle 策略](swizzle.md)　一个核处理哪些块，块在原矩阵中的起点在哪里。
- [双缓冲流水](pipeline.md)　把多轮收发与计算连接起来。
- [同步机制](synchronization.md)　区分本核、本卡、对端和全卡的等待条件。

## 常用术语

| 术语 | 含义 |
| --- | --- |
| rank / RankSize | rank 是通信组中的编号，范围为 `[0, RankSize)`。样例通常每卡一个进程，RankSize 表示参与的总卡数。 |
| AIC / AIV | AIC 负责矩阵乘。AIV 可执行向量计算、数据搬运和通信控制。具体分工由 Kernel 决定。 |
| GM / UB | GM 是设备全局内存。UB 是 AIV 核内的临时存储，不能直接当作另一核的缓冲区。 |
| Dense / MoE | Dense 表示稠密模型。MoE 按路由结果把 Token 交给选中的专家，各专家实际收到的行数可以不同。 |
| 对称内存 | 参与卡按一致顺序分配、通过相同偏移定位的通信内存。对端的实际地址由通信后端转换。 |
