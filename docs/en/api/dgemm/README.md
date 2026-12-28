# DGEMM Components

[简体中文](../../../zh/api/dgemm/README.md)

DGEMM components organize distributed matrix multiplication and fused compute-communication interfaces by Device, Kernel, Block and Tile layers.

| Layer | Content |
| --- | --- |
| [Device](device/README.md) | Host argument conversion, workspace queries and Kernel launch. |
| [Kernel](kernel/README.md) | Fused matrix multiplication and collective orchestration. |
| [Block](block/README.md) | Matrix-block partitioning and core-level scheduling. |
| [Tile](tile/README.md) | Tile transfers, layouts and NZ padding. |
