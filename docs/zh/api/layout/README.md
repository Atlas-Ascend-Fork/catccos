# 分布式布局

[English](../../../en/api/layout/README.md)

> [代码位置](../../../../include/catccos/layout) · [CATCCOS API 列表](../README.md) · [算子样例](../../operators.md)

用 `[行号, 列号, 卡号]` 定位多卡矩阵中的元素。步长和偏移以元素为单位。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [DistRowMajor](dist_matrix.md) | 设置行主序矩阵的形状和步长，计算元素偏移并获取子块布局。 |

例如，[`DistRowMajor{4, 8, 2}`](dist_matrix.md#接口索引) 的步长为 `[8, 1, 32]`。卡 1 上的元素 `[1, 2]` 位于偏移 `1 × 8 + 2 × 1 + 1 × 32 = 42`。若每个元素占 2 字节，对应字节偏移为 84。
