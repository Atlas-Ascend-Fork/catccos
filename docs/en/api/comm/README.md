# Communication Components

[简体中文](../../../zh/api/comm/README.md)

Communication components organize cross-rank transfers, scheduling and synchronization by Kernel, Block and Tile layers.

| Layer | Content |
| --- | --- |
| [Kernel](kernel/README.md) | Collectives, hierarchical communication and global barriers. |
| [Block](block/README.md) | Communication-block assignment, peer selection and block scheduling. |
| [Tile](tile/README.md) | Local or remote Tile transfers and ready synchronization. |
| [Communication policies](comm_dispatch_policy.md) | UDMA, MTE and RDMA dispatch policies. |
