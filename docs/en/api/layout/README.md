# Distributed layouts

[简体中文](../../../zh/api/layout/README.md)

> [Source](../../../../include/catccos/layout) · [CATCCOS API List](../README.md) · [Operator examples](../../operators.md)

Locate an element in a distributed matrix by `[row, column, rank]`. Strides and offsets are in elements.

## API List

| Component | Description |
| --- | --- |
| [DistRowMajor](dist_matrix.md) | Set the shape and strides of a row-major matrix, calculate offsets and get submatrix layouts. |

For example, [`DistRowMajor{4, 8, 2}`](dist_matrix.md#api-index) has strides `[8, 1, 32]`. Element `[1, 2]` on rank 1 is at offset `1 × 8 + 2 × 1 + 1 × 32 = 42`, or 84 bytes for two-byte elements.
