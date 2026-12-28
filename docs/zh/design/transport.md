# 通信方式与分组

[English](../../en/design/transport.md)

[通算融合设计](README.md) · [分层 AllToAll 样例](../../../examples/ascend950_hierarchical_alltoall/README.md)

## 1 选择搬运方向

以卡 0 上的 AIV 发起操作为例。`PUT` 把本卡数据写给卡 1，`GET` 把卡 1 的数据读回本卡。调用前先确定哪个参数代表远端通信区，避免给远端地址重复加偏移。

| 方式 | 数据从哪里来 | 结果写到哪里 |
| --- | --- | --- |
| PUT | 卡 0 的源张量 | 卡 1 的目标区 |
| GET | 卡 1 的源张量 | 卡 0 的目标区 |

方向由 [CopyDirect](../api/detail/remote_copy_type.md) 指定。算子名称里的 AllGather、AllToAll 描述最终数据布局，具体采用 PUT 还是 GET 要看 [Tile 特化](../api/comm/tile/tile_remote_copy.md)。

## 2 选择通信方式

[HierarchicalCommSwizzle](../api/comm/block/comm_block_hierarchical_swizzle.md) 按编号分组。下表假设两台机器各 16 张卡，卡 0～15 在同一 UDMA 域，卡 16～31 在另一域，`GroupSize = 16`。

| 卡 0 访问 | 选择条件 | 通信方式 | 本轮怎样搬运 |
| --- | --- | --- | --- |
| 卡 0 | 对端就是本卡 | MTE | 按行切块，再按 Tile 经过 UB 搬运。 |
| 卡 1～15 | 对端不同，分组号相同 | UDMA | 提交当前窗口内该对端的分片。 |
| 卡 16～31 | 分组号不同 | RDMA | 通过跨组网络提交该对端的分片。 |

分组号取 `rank / GroupSize` 的整数商。**先核实链路，再安排 rank 顺序**。编号连续本身不能证明设备之间可使用 UDMA。若单机存在多个通信域，应核实对应样例是否支持该分组和所需后端。

上表适用于分层调度器。普通 AllGather 也可以用 MTE 跨卡搬运。QuantMatmul + AllToAll 在计算时把本卡分片直接写入 Y，省去一次本卡搬运。

## 3 确定分片和队列

每个对端在当前窗口占一个 `[rows, columns]` 逻辑矩阵。设 `rows = 257`、`CommBlockM = 64`，各块都覆盖全部逻辑列。

| 路径 | 调度器交出的块 | 搬运层的处理 |
| --- | --- | --- |
| MTE | 64、64、64、64、1 行 | [TileSwizzle](../api/comm/block/comm_block_hierarchical_copy.md) 继续划分核内能处理的 Tile。 |
| UDMA / RDMA | 1 个 257 行的逻辑块 | 连续矩阵可以合并提交。有行间空隙时按行处理，避免传输填充数据。 |

QP 是队列对。启用多个 QP 时，同一个 AIV 可把当前对端的数据分给多条队列，负责这个对端的核数不随之增加。分层搬运实现预留最多 4 条队列，单次网络请求按 256 MiB 分段。调用方还要检查所在样例与 SHMEM 初始化的限制。

继续阅读 [分块调度](swizzle.md) 和 [队列的等待时机](synchronization.md)。
