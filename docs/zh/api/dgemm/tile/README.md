# 矩阵乘 Tile

[English](../../../../en/api/dgemm/tile/README.md)

> [代码位置](../../../../../include/catccos/dgemm/tile) · [CATCCOS API 列表](../../README.md) · [算子样例](../../../operators.md)

为矩阵 A 和 B 分别选择从 GM 到 L1 的搬运方式。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [PaddingNZPackedTileCopyTla](padding_nz_packed_tile_copy_tla.md) | Atlas A2 / Atlas A3 上的 MatMul AllReduce 根据 A、B 各自的补齐开关，按原布局或已补齐的 NZ 布局读取数据。 |
