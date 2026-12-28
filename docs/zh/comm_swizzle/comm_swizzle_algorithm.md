# CommSwizzle 通信调度

[English](../../en/comm_swizzle/comm_swizzle_algorithm.md)

> [代码位置](../../../include/catccos/catccos.hpp) · [API 说明](../api/catccos.md) · [计算与通信分块](../design/swizzle.md)

## 功能说明

`CommSwizzle::GetCoord` 把任务号转换为 `[行块号, 列块号, 目标卡号]`。当多个核同时搬运不同数据块时，错开它们访问的目标卡可以分散链路负载。

![4 个数据块分配到 4 张卡的任务编号](../images/comm_swizzle.svg)

## 参数说明

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `gridShape` | `DistMatrixCoord` | `[行块数, 列块数, 卡数]`，三维，每维 `uint32_t`。 |
| `coreSplit` | `Catlass::MatrixCoord` | `[数据方向核数, 卡方向核数]`，二维，每维 `uint32_t`。 |
| `loopIdx` | `uint32_t` | 当前线性任务号，从 0 开始。 |

## 计算过程

先写出通用关系。设 `numBlocks = gridShape.row() × gridShape.column()`，`rankSize = gridShape.rank()`，`dataCores = coreSplit.row()`，`rankCores = coreSplit.column()`。`CommSwizzle` 先按数据块和核方向分组，再将组内任务映射到目标卡，避免多个核集中访问同一链路。

以 `gridShape = [2, 3, 4]`、`coreSplit = [2, 3]`、方向 0 为例。矩阵共有 `numBlocks = 2 × 3 = 6` 个块，4 张卡，每组有 `rankCores = 3` 个卡方向任务。对组内块号 `b` 和调整前卡号 `r`：

1. 计算 `stride = numBlocks / dataCores = 6 / 2 = 3`，令 `offset = r × stride`。
2. 目标卡号按 `dst = (offset + offset / rankSize + b) % rankSize` 计算，除法取整数商。
3. 块号还原为 `[b / gridShape.column(), b % gridShape.column()]`，再附上 `dst`。

| 任务号 | 块号 b | 调整前卡号 r | 返回坐标 |
| --- | --- | --- | --- |
| 0 | 0 | 0 | `[0, 0, 0]` |
| 1 | 1 | 0 | `[0, 1, 1]` |
| 2 | 2 | 0 | `[0, 2, 2]` |
| 3 | 0 | 1 | `[0, 0, 3]` |
| 4 | 1 | 1 | `[0, 1, 0]` |
| 5 | 2 | 1 | `[0, 2, 1]` |

在 ReduceScatter 或 AllReduce 等多卡归约场景中，`IS_DETERMINISTIC = true` 固定任务分组宽度，使数据块按确定顺序归约各来源卡，避免浮点累加顺序变化造成非确定性误差。末组不足时，`false` 按剩余块数缩小组宽，`true` 保持完整组宽，调用方需处理超出有效范围的位置。方向 1 将分组轴切换到卡维。

可结合仓库中的 `comm_swizzle_animation.py` 查看其他配置下的任务顺序。
