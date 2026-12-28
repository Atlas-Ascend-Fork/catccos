# 通信组件

[English](../../../en/api/comm/README.md)

通信组件按 Kernel、Block 和 Tile 层组织跨卡搬运、调度与同步接口。

| 层次 | 内容 |
| --- | --- |
| [Kernel](kernel/README.md) | 集合通信、分层通信和全卡同步。 |
| [Block](block/README.md) | 通信块分配、对端选择和块级调度。 |
| [Tile](tile/README.md) | 单个 Tile 的本地/远端搬运与就绪同步。 |
| [通信调度策略](comm_dispatch_policy.md) | UDMA、MTE、RDMA 等通信调度策略。 |
