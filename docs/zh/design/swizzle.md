# Swizzle 策略

[English](../../en/design/swizzle.md)

[通算融合设计](README.md) · [计算调度](../api/dgemm/block/README.md) · [通信调度](../api/comm/block/README.md)

Swizzle 根据任务号选择要处理的矩阵块。改变遍历顺序不改变矩阵的逻辑布局。图中的数字表示任务编号。不同核可以同时执行不同编号的任务。

## 1 计算块的遍历顺序

![4 行 4 列矩阵中，两个方向的分组蛇形遍历](../images/matrix_swizzle.svg)

以 [MatrixSwizzle](../api/catccos.md) 的 `SWIZZLE_OFFSET = 2` 为例。`SWIZZLE_DIRECTION = 0` 时，第 0、1 号任务处理第 0 列的前两行。任务 8 从右侧开始处理下两行。方向为 1 时，将行、列的角色互换。

[AllGather 的计算调度器](../api/dgemm/block/block_swizzle_allgather.md) 还要从行块号还原来源卡号。设每个来源有两行块，展平行号 3 对应来源卡 1 的第 1 行块。

## 2 通信块与目标卡

![相同任务在错开访问前后的目标卡](../images/comm_swizzle.svg)

图中 `gridShape = [2, 2, 4]` 表示每卡 2 行块、2 列块，共 4 卡。`coreSplit = [2, 2]`。把行列展平后，块 1 是原矩阵第 0 行、第 1 列。左图的任务 0、1 都访问卡 0，右图把任务 1 移到卡 1。

[CommSwizzle](../comm_swizzle/comm_swizzle_algorithm.md) 改变相邻任务访问的卡号。[HierarchicalCommSwizzle](../api/comm/block/comm_block_hierarchical_swizzle.md) 则把逻辑核号直接映射到对端，再按链路决定本核需要处理几个块。

## 3 从块坐标得到张量地址

1. 用 `GetBlockCoord` 取得块号。例如 `[1, 0]` 表示第 1 行块、第 0 列块。
2. 乘上满块形状。若满块为 `[64, 128]`，元素起点为 `[64, 0]`。
3. 按剩余行列裁剪。总行数为 96 时，第二块只有 32 行。
4. 用[布局](../api/layout/dist_matrix.md)的实际步长求偏移。如果行步长为 160 个元素，起点偏移为 `64 × 160 = 10240` 个元素。

传入指针已经指向当前轮起点时，只叠加轮内偏移。写回最终输出时，还要加上来源卡和绝对行号对应的位置。
