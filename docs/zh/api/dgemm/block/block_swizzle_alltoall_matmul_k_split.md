# GemmBlockSwizzleAllToAllMatmulKSplit

[English](../../../../en/api/dgemm/block/block_swizzle_alltoall_matmul_k_split.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

MXFP8 AllToAll MatMul Split K 算子的 Block 层计算分块实现，适用于 Ascend 950PR&950DT 系列产品 平台。

适用算子　AllToAll MatMul Split K　·　模型类型　Dense

[查看分块走位图](../../../design/swizzle.md)

**继承关系** `GemmBlockSwizzleAllToAllMatmulKSplit` 是结构体模板，无显式基类。模板参数只控制分块顺序，K 分片对应的真实来源由计算块确定。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`GemmBlockSwizzleAllToAllMatmulKSplit`](#gemmblockswizzlealltoallmatmulksplit) | 按 M、N 对输出分块，每块覆盖完整 K 维和一张卡。 |
| [`GetCoreLoops`](#getcoreloops) | 返回 M 维块数、N 维块数和卡数的乘积。 |
| [`GetBlockCoord`](#getblockcoord) | 返回块编号对应的坐标，包含所在卡维度。 |
| [`GetBlockOffset`](#getblockoffset) | 将任务号或迭代位置换算成当前块在矩阵中的偏移。 |
| [`GetActualBlockShapeByOffset`](#getactualblockshapebyoffset) | 按元素偏移裁剪边界块，返回有效维度。 |
| [`GetActualBlockShape`](#getactualblockshape) | 返回裁剪到矩阵边界后的有效块形状。 |
| [`GetSymmetricStageStride`](#getsymmetricstagestride) | 返回相邻对称缓冲槽的起点距离，以 A 的元素数为单位。 |

## 模板参数

### [`GemmBlockSwizzleAllToAllMatmulKSplit`](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L35)

```cpp
template <uint32_t SWIZZLE_OFFSET = 1, uint32_t SWIZZLE_DIRECTION = 0>
struct GemmBlockSwizzleAllToAllMatmulKSplit;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `SWIZZLE_OFFSET` | `uint32_t = 1` | 每组的行块数或列块数，须大于 0。 |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | `0` 按行分组，`1` 按列分组。 |

## 接口说明

### `GemmBlockSwizzleAllToAllMatmulKSplit`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L44](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L44) · [L47](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L47)

### 功能说明

按 M、N 对输出分块，每块覆盖完整 K 维和一张卡。

### 函数原型

```cpp
CATLASS_DEVICE GemmBlockSwizzleAllToAllMatmulKSplit() = default;
CATLASS_DEVICE GemmBlockSwizzleAllToAllMatmulKSplit(
    DistGemmCoord const& problemShape_, MatrixCoord const& tileShapeMN_, uint32_t commRows_,
    int64_t alignedLocalK_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape_` | `DistGemmCoord const&` | `[m, n, k, rank]`，四维，每维 `uint32_t`。本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `tileShapeMN_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `commRows_` | `uint32_t` | 本轮通信或接收窗口的行数。 |
| `alignedLocalK_` | `int64_t` | 接收区中每个 A 分片补齐后的行步长，以元素为单位。 |

### 约束说明

分块、`commRows` 和对齐后的 K 维长度须为正。`SWIZZLE_DIRECTION` 取 0 或 1，分组大小须为正。

### 调用示例

```cpp
// 用本轮矩阵形状和接收槽行数配置 K 分片调度器。
using Scheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllToAllMatmulKSplit<>;
Scheduler scheduler(problemShape, tileShapeMN, commRows, alignedLocalK);
```

### `GetCoreLoops`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L56](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L56)

### 功能说明

返回 M 维块数、N 维块数和卡数的乘积。

### 函数原型

```cpp
CATLASS_DEVICE uint32_t GetCoreLoops() const;
```

### 参数说明

无显式参数。

### 约束说明

使用已按分块形状初始化的调度器。返回所有核共享的任务总数。

### 调用示例

```cpp
// 取循环上界，后续各核按核数步进。
auto tasks = scheduler.GetCoreLoops();
```

### `GetBlockCoord`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L59](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L59)

### 功能说明

返回块编号对应的坐标，包含所在卡维度。

返回值为 `[m, n, k, rank]`，四维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE DistGemmCoord GetBlockCoord(uint32_t loopIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `loopIdx` | `uint32_t` | 展开后的任务序号，从 0 开始。 |

### 约束说明

`loopIdx` 须小于 `GetCoreLoops()`。返回块号，不能直接用作元素偏移。

### 调用示例

```cpp
// 把分配到的有效任务号转换为四维块号。
auto block = scheduler.GetBlockCoord(loopIdx);
```

### `GetBlockOffset`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L93](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L93)

### 功能说明

将任务号或迭代位置换算成当前块在矩阵中的偏移。

返回值为 `[m, n, k, rank]`，四维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE DistGemmCoord GetBlockOffset(uint32_t loopIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `loopIdx` | `uint32_t` | 展开后的任务序号，从 0 开始。 |

### 约束说明

`loopIdx` 须小于 `GetCoreLoops()`。各维偏移已乘分块大小。

### 调用示例

```cpp
// 定位当前计算块的首行、首列和来源。
auto offset = scheduler.GetBlockOffset(loopIdx);
```

### `GetActualBlockShapeByOffset`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L96](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L96)

### 功能说明

按元素偏移裁剪边界块，返回有效维度。

返回值为 `[m, n, k, rank]`，四维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE DistGemmCoord GetActualBlockShapeByOffset(DistGemmCoord blockOffset) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `DistGemmCoord` | `[m, n, k, rank]`，四维，每维 `uint32_t`。以元素为单位的块起点，区分输入和输出坐标系。 |

### 约束说明

传入元素偏移，起点须在问题形状内。

### 调用示例

```cpp
// 按起点裁剪尾块，防止读写越界。
auto offset = scheduler.GetBlockOffset(loopIdx);
auto actual = scheduler.GetActualBlockShapeByOffset(offset);
```

### `GetActualBlockShape`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L102](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L102)

### 功能说明

返回裁剪到矩阵边界后的有效块形状。

返回值为 `[m, n, k, rank]`，四维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE DistGemmCoord GetActualBlockShape(DistGemmCoord blockCoord) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockCoord` | `DistGemmCoord` | `[m, n, k, rank]`，四维，每维 `uint32_t`。当前任务的块坐标，以块为单位。 |

### 约束说明

传入网格中的块编号，不能传已乘分块大小的偏移。

### 调用示例

```cpp
// 直接用任务的块编号计算有效范围。
auto block = scheduler.GetBlockCoord(loopIdx);
auto actual = scheduler.GetActualBlockShape(block);
```

### `GetSymmetricStageStride`

**源码** [`block_swizzle_alltoall_matmul_k_split.hpp` L109](../../../../../include/catccos/dgemm/block/block_swizzle_alltoall_matmul_k_split.hpp#L109)

### 功能说明

返回相邻对称缓冲槽的起点距离，以 A 的元素数为单位。

每个槽按 `[来源卡, 通信行, 补齐后的本地 K]` 连续存放，返回 `rankSize × commRows × alignedLocalK`。

### 函数原型

```cpp
CATLASS_DEVICE int64_t GetSymmetricStageStride(uint32_t rankSize) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankSize` | `uint32_t` | 每个缓冲槽容纳的来源卡数。 |

### 约束说明

`rankSize` 须与接收槽分配时使用的来源卡数一致。返回元素数，换算字节数时需考虑元素类型。

### 调用示例

```cpp
// 定位下一轮的对称接收槽。
auto stride = scheduler.GetSymmetricStageStride(rankSize);
```

## 样例与源码

- [`ascend950_mxfp8_alltoall_matmul_split_k_urma`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README.md) · [`ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h)
