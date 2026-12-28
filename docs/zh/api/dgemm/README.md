# DGEMM 组件

[English](../../../en/api/dgemm/README.md)

DGEMM 组件按 Device、Kernel、Block 和 Tile 层组织分布式矩阵乘及通算融合接口。

| 层次 | 内容 |
| --- | --- |
| [Device](device/README.md) | Host 参数转换、工作区查询和 Kernel 启动。 |
| [Kernel](kernel/README.md) | 矩阵乘与集合通信的融合编排。 |
| [Block](block/README.md) | 矩阵块切分和核级调度。 |
| [Tile](tile/README.md) | 矩阵块搬运、布局和 NZ 补齐。 |
