# Core types and utilities

[简体中文](../../zh/api/common.md)

> [Source](../../../include/catccos) · [CATCCOS API List](README.md) · [Operator examples](../operators.md)

Construct distributed coordinates and calculate strides, capacity and padded matrix layouts.

## API List

| Component | Description |
| --- | --- |
| [Coordinate and Layout Utilities](catccos.md) | Compute multidimensional coordinates, offsets and storage requirements. Choose whether to pad matrix storage. |
| [DistMatrixCoord / DistGemmCoord](dist_coord.md) | Describe a matrix with `[row, column, rank]` or a GEMM with `[M, N, K, rank]`. The last dimension gives the number of ranks for a shape and the rank ID for a position. |
| [SymmMatrixCoord](symm_coord.md) | Use `[row, column, local rank, peer rank]` to describe a transfer and extract the coordinates at each end. |
