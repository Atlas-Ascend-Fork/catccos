# GemmBlockSwizzleAllGatherMesh

[English](../../../../en/api/dgemm/block/block_swizzle_allgather.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

将 AllGather 后的矩阵乘任务分配到各个计算核。

适用算子　AllGather MatMul、MX AllGather MatMul　·　模型类型　Dense

[查看矩阵分块走位图](../../../design/swizzle.md)

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`GemmBlockSwizzleAllGatherMesh`](#gemmblockswizzleallgathermesh) | 为 AllGather MatMul 按分组交替改变遍历方向，确定每个计算块的位置。 |

### GemmBlockSwizzleAllGatherMesh · 5 个成员接口

| 接口名 | 描述 |
| --- | --- |
| [`GetCoreLoops()`](#gemmblockswizzleallgathermeshgetcoreloops) | 计算全部卡的分块任务总数。 |
| [`GetBlockCoord()`](#gemmblockswizzleallgathermeshgetblockcoord) | 由线性任务号还原块编号与来源卡。 |
| [`GetBlockOffset()`](#gemmblockswizzleallgathermeshgetblockoffset) | 由线性任务号直接计算数据块起点。 |
| [`GetActualBlockShapeByOffset()`](#gemmblockswizzleallgathermeshgetactualblockshapebyoffset) | 按起始偏移取得各维实际大小，处理尾块。 |
| [`GetActualBlockShape()`](#gemmblockswizzleallgathermeshgetactualblockshape) | 按块编号取得各维实际大小，处理尾块。 |

## `GemmBlockSwizzleAllGatherMesh`

**源码** [`block_swizzle_allgather.hpp` L31](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L31) · [L38](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L38) · [L41](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L41) · [L48](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L48) · 调度结构体 · `Catccos::DGemm::Block`

### 功能说明

为 AllGather MatMul 按分组交替改变遍历方向，确定每个计算块的位置。

**继承关系** 类模板，无显式基类。两个模板参数决定分组大小和遍历方向。

### 函数原型

```cpp
template <uint32_t SWIZZLE_OFFSET = 1, uint32_t SWIZZLE_DIRECTION = 0>
struct GemmBlockSwizzleAllGatherMesh {
    // 默认构造，使用前先设置网格。
    GemmBlockSwizzleAllGatherMesh() = default;
    // 完整指定各维块大小。
    GemmBlockSwizzleAllGatherMesh(
        DistGemmCoord const& problemShape_,
        DistGemmCoord const& tileShape_);
    // 由二维块大小补齐其余维度。
    GemmBlockSwizzleAllGatherMesh(
        DistGemmCoord const& problemShape_,
        MatrixCoord const& tileShapeMN_);
    // 其余成员见下方说明。
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `SWIZZLE_OFFSET` | `uint32_t，默认 1` | 每组的行块数或列块数，取正整数。 |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | 0 按行分组，奇数组反向遍历列。1 按列分组，奇数组反向遍历行。 |

**构造参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `problemShape_` | `DistGemmCoord const&` | [M, N, K, 来源数]（4 维，每维 uint32_t）。M 是每个来源的 A 行数，N 是 B 列数，K 是公共维长度。若本卡已单独计算，来源数为 RankSize − 1。 |
| `tileShape_` | `DistGemmCoord const&` | [分块 M, 分块 N, 分块 K, 覆盖来源数]（4 维，每维 uint32_t）。依次为输出块行数、列数、公共维长度和一个块包含的来源数。各维均须大于 0，当前调度需覆盖完整 K。 |
| `tileShapeMN_` | `MatrixCoord const&` | [分块 M, 分块 N]（2 维，每维 uint32_t）。指定输出块行数和列数。K 覆盖整个公共维，每块只处理 1 个来源。 |

### 输出 调度对象，按各维的分块大小向上取整，得到 M、N、K 和来源维的块数

### 约束说明

`SWIZZLE_OFFSET` 和分块长度须为正，`SWIZZLE_DIRECTION` 取 0 或 1。

GetBlockCoord 返回的 K 块号恒为 0。按完整 K 切块，避免把 K 方向的额外循环当作独立计算块。

### 调用示例

**同一矩阵，按行分组与按列分组**

两个来源，每个来源有 2 个 M 块、4 个 N 块。先把来源和 M 展成 4 行，K 不分块。图中 SWIZZLE_OFFSET = 2，便于观察折返。

![两个来源的 4 × 4 网格在两种方向下的任务编号](../../../images/matrix_swizzle.svg)

方向 0 从任务 7 到 8 时转到下一组，随后向左。方向 1 转到右边一组，随后向上。这里的来源序号只在当前调度范围内有效。若已先算本卡，仍需跳过本卡编号。

[GetBlockCoord L59](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L59)

**AllGather MatMul** · AIC 分配已接收的远端矩阵乘任务

本卡的 A 已单独计算。远端部分只调度 RankSize − 1 个来源，AIC 按核号领取任务，尾块按实际大小计算。

```cpp
// 每组最多覆盖 7 个列块，方向 1 让相邻组反向遍历行块。
using Scheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;
// 本轮规模为 [有效 M, N, K, RankSize − 1]。只传 [分块 M, 分块 N] 时，每块覆盖完整 K。
Scheduler scheduler(actualProblemShape, blockShape.GetCoordMN());

// 在当前槽就绪后，每个 AIC 按核数为步长领取自己的计算任务。
for (uint32_t i = aicoreIdx; i < scheduler.GetCoreLoops(); i += aicoreNum) {
    // offset 为 [M 偏移, N 偏移, K 偏移, 来源偏移]，shape 是各维的实际大小。
    auto offset = scheduler.GetBlockOffset(i);
    auto shape = scheduler.GetActualBlockShapeByOffset(offset);
    // 远端任务序号不包含本卡。还原实际卡号后，才能定位接收槽中的 A。
    auto srcRank = offset.rank();
    if (srcRank >= params.rankIdx) {
        ++srcRank;
    }
    // 后续按 srcRank 和 offset 定位矩阵，用 shape 限制尾块的有效范围。
}
```

**源码位置** [调度参数 L67](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L67) · [远端计算循环 L261](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L261)

**相关接口** [`DistGemmCoord`](../../../../../include/catccos/dist_coord.hpp#L72)

## `GemmBlockSwizzleAllGatherMesh::GetCoreLoops()`

**源码** [`block_swizzle_allgather.hpp` L56](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L56) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### 功能说明

计算全部卡的分块任务总数。

### 函数原型

```cpp
uint32_t GetCoreLoops() const;
```

### 参数说明

无显式参数，读取已计算的各维块数。

### 输出 uint32_t。M、N、K 和卡维的块数相乘得到任务总数

### 约束说明

使用已按分块形状初始化的调度器。返回所有核共享的任务总数。

### 调用示例

```cpp
// 取循环上界，后续各核按核数步进。
auto tasks = scheduler.GetCoreLoops();
```

## `GemmBlockSwizzleAllGatherMesh::GetBlockCoord()`

**源码** [`block_swizzle_allgather.hpp` L59](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L59) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### 功能说明

由线性任务号还原块编号与来源卡。

### 函数原型

```cpp
DistGemmCoord GetBlockCoord(uint32_t loopIdx) const;
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | 输入 | 任务编号，从 0 开始，小于 GetCoreLoops()。 |

### 输出 DistGemmCoord [M 块号, N 块号, K 块号, 来源块号]（4 维，每维 uint32_t）。将来源维与 M 维合并后分组遍历，K 块号恒为 0。若已单独处理本卡，来源序号需跳过本卡才能得到实际卡号

### 约束说明

`loopIdx` 须小于 `GetCoreLoops()`。返回块号，不能直接用作元素偏移。

### 调用示例

```cpp
// 把分配到的有效任务号转换为四维块号。
auto block = scheduler.GetBlockCoord(loopIdx);
```

## `GemmBlockSwizzleAllGatherMesh::GetBlockOffset()`

**源码** [`block_swizzle_allgather.hpp` L93](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L93) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### 功能说明

由线性任务号直接计算数据块起点。

### 函数原型

```cpp
DistGemmCoord GetBlockOffset(uint32_t loopIdx) const;
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | 输入 | 任务编号，从 0 开始，小于 GetCoreLoops()。 |

### 输出 DistGemmCoord [M 偏移, N 偏移, K 偏移, 来源偏移]（4 维，每维 uint32_t）。各维块号乘以对应分块大小，分别得到 A 的起始行、B 的起始列、公共维起点和来源序号

### 约束说明

`loopIdx` 须小于 `GetCoreLoops()`。各维偏移已乘分块大小。

### 调用示例

```cpp
// 定位当前计算块的首行、首列和来源。
auto offset = scheduler.GetBlockOffset(loopIdx);
```

## `GemmBlockSwizzleAllGatherMesh::GetActualBlockShapeByOffset()`

**源码** [`block_swizzle_allgather.hpp` L96](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L96) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### 功能说明

按起始偏移取得各维实际大小，处理尾块。

### 函数原型

```cpp
DistGemmCoord GetActualBlockShapeByOffset(DistGemmCoord blockOffset) const;
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockOffset` | `DistGemmCoord` | 输入 | [M 偏移, N 偏移, K 偏移, 来源偏移]（4 维，每维 uint32_t）。依次定位 A 的起始行、B 的起始列、公共维起点和起始来源序号。 |

### 输出 DistGemmCoord [有效 M, 有效 N, 有效 K, 来源数]（4 维，每维 uint32_t）。前三维为输出块行数、列数和公共维长度。各维取分块大小和剩余长度的较小值。调用前需确认起点在有效范围内

### 约束说明

传入元素偏移，起点须在问题形状内。

### 调用示例

```cpp
// 按起点裁剪尾块，防止读写越界。
auto offset = scheduler.GetBlockOffset(loopIdx);
auto actual = scheduler.GetActualBlockShapeByOffset(offset);
```

## `GemmBlockSwizzleAllGatherMesh::GetActualBlockShape()`

**源码** [`block_swizzle_allgather.hpp` L102](../../../../../include/catccos/dgemm/block/block_swizzle_allgather.hpp#L102) · `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh`

### 功能说明

按块编号取得各维实际大小，处理尾块。

### 函数原型

```cpp
DistGemmCoord GetActualBlockShape(DistGemmCoord blockCoord);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockCoord` | `DistGemmCoord` | 输入 | [M 块号, N 块号, K 块号, 来源块号]（4 维，每维 uint32_t）。从 0 开始的块编号。分别乘以对应分块大小得到起点，当前调度的 K 块号为 0。 |

### 输出 DistGemmCoord [有效 M, 有效 N, 有效 K, 来源数]（4 维，每维 uint32_t）。前三维为输出块行数、列数和公共维长度。各维取分块大小和剩余长度的较小值。调用前需确认起点在有效范围内

### 约束说明

传入网格中的块编号，不能传已乘分块大小的偏移。

### 调用示例

```cpp
// 直接用任务的块编号计算有效范围。
auto block = scheduler.GetBlockCoord(loopIdx);
auto actual = scheduler.GetActualBlockShape(block);
```

## 样例与源码

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../../../operators.md)。
