# Swizzle Strategies

[简体中文](../../zh/design/swizzle.md)

[Fusing Communication and Computation](README.md) · [Compute Scheduling](../api/dgemm/block/README.md) · [Communication Scheduling](../api/comm/block/README.md)

A swizzle maps a task index to a matrix block. Changing the traversal order preserves the logical matrix layout. The numbers in the diagrams are task indices. Different cores can run tasks with different indices concurrently.

## 1 Traversing Compute Blocks

![Two directions of grouped serpentine traversal in a four-by-four matrix](../images/matrix_swizzle.svg)

Consider [MatrixSwizzle](../api/catccos.md) with `SWIZZLE_OFFSET = 2`. When `SWIZZLE_DIRECTION = 0`, tasks 0 and 1 process the first two rows of column 0. Task 8 starts the next pair of rows from the right. Direction 1 swaps the roles of rows and columns.

The [AllGather compute scheduler](../api/dgemm/block/block_swizzle_allgather.md) also recovers the source rank from the row block index. With two row blocks per source, flattened row block index 3 maps to row block 1 on source rank 1.

## 2 Communication Blocks and Destination Ranks

![Destination ranks for the same tasks before and after staggering accesses](../images/comm_swizzle.svg)

In the diagram, `gridShape = [2, 2, 4]` specifies two row blocks and two column blocks per rank across four ranks. The core partition is `coreSplit = [2, 2]`. After flattening the rows and columns, block 1 corresponds to row 0, column 1 of the original block grid. On the left, tasks 0 and 1 both access rank 0. On the right, task 1 accesses rank 1.

[CommSwizzle](../comm_swizzle/comm_swizzle_algorithm.md) staggers the ranks accessed by adjacent tasks. [HierarchicalCommSwizzle](../api/comm/block/comm_block_hierarchical_swizzle.md) maps each logical core index directly to a peer and uses the link type to determine how many blocks the core handles.

## 3 Converting Block Coordinates to Tensor Addresses

1. Call `GetBlockCoord` to obtain the block indices. For example, `[1, 0]` denotes row block 1 and column block 0.
2. Multiply by the full block shape. For a full block of shape `[64, 128]`, the first element is at `[64, 0]`.
3. Clip the block to the remaining rows and columns. With 96 rows in total, the second block has only 32 rows.
4. Compute the offset using the actual strides in the [layout](../api/layout/dist_matrix.md). With a row stride of 160 elements, the starting offset is `64 × 160 = 10240` elements.

If the supplied pointer already addresses the start of the current round, add only the offset within the round. When writing the final output, also account for the source rank and absolute row index.
