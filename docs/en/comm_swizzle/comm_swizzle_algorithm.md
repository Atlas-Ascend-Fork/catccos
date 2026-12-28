# CommSwizzle Communication Scheduling

[简体中文](../../zh/comm_swizzle/comm_swizzle_algorithm.md)

> [Source](../../../include/catccos/catccos.hpp) · [API Reference](../api/catccos.md) · [Compute and Communication Blocks](../design/swizzle.md)

## Description

`CommSwizzle::GetCoord` converts a task index to `[row block index, column block index, destination rank]`. When multiple cores transfer different blocks concurrently, staggering their destination ranks helps distribute the load across links.

![Task indices for four data blocks distributed across four ranks](../images/comm_swizzle.svg)

## Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `gridShape` | `DistMatrixCoord` | `[row block count, column block count, rank count]`, with `uint32_t` for each dimension. |
| `coreSplit` | `Catlass::MatrixCoord` | `[cores along the data dimension, cores along the rank dimension]`, with `uint32_t` for each dimension. |
| `loopIdx` | `uint32_t` | Zero-based linear task index. |

## Computing the Coordinates

Start with the general relationships. Let `numBlocks = gridShape.row() × gridShape.column()`, `rankSize = gridShape.rank()`, `dataCores = coreSplit.row()`, and `rankCores = coreSplit.column()`. `CommSwizzle` groups tasks by data blocks and core direction, then maps each group to destination ranks to spread link traffic.

Use `gridShape = [2, 3, 4]`, `coreSplit = [2, 3]`, and direction 0 as an example. The matrix has `numBlocks = 2 × 3 = 6` blocks and four ranks. Each group has `rankCores = 3` rank-direction tasks. For grouped block index `b` and rank index `r` before shifting:

1. Compute `stride = numBlocks / dataCores = 6 / 2 = 3` and set `offset = r × stride`.
2. Compute the destination rank as `dst = (offset + offset / rankSize + b) % rankSize`, using integer division.
3. Restore the block coordinates as `[b / gridShape.column(), b % gridShape.column()]` and append `dst`.

| Task Index | Block Index b | Rank Index r Before Shifting | Returned Coordinates |
| --- | --- | --- | --- |
| 0 | 0 | 0 | `[0, 0, 0]` |
| 1 | 1 | 0 | `[0, 1, 1]` |
| 2 | 2 | 0 | `[0, 2, 2]` |
| 3 | 0 | 1 | `[0, 0, 3]` |
| 4 | 1 | 1 | `[0, 1, 0]` |
| 5 | 2 | 1 | `[0, 2, 1]` |

For ReduceScatter or AllReduce, `IS_DETERMINISTIC = true` fixes the task-group width. A data block is then reduced from source ranks in a deterministic order, avoiding floating-point differences caused by changing accumulation order. For a partial final group, `false` shrinks the group width to the remaining blocks, while `true` preserves the full width and requires the caller to handle out-of-range positions. Direction 1 switches the grouping axis to the rank dimension.

The repository `comm_swizzle_animation.py` script can be used to inspect task orders for other configurations.
The repository `comm_swizzle_animation.py` script can be used to inspect task orders for other configurations.
