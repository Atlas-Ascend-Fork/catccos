# BlockMmadSchedulerAllToAllVAllGather

[English](../../../../en/api/dgemm/block/block_scheduler_alltoallv_allgather.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

AllToAllV Grouped MatMul 算子的 Block 层计算调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。

适用算子　AllToAllV Grouped MatMul　·　模型类型　MoE

**继承关系** `BlockMmadSchedulerAllToAllVAllGather<MoeConstraints_>` 是结构体模板，无显式基类。默认使用 `DefaultMoeConstraints` 限制专家和卡的数量。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockMmadSchedulerAllToAllVAllGather`](#blockmmadscheduleralltoallvallgather) | 根据各专家的 Token 数计算通信轮数和输出行偏移。 |
| [`GetCommLoops`](#getcommloops) | 返回完成当前问题所需的通信轮数。 |
| [`UpdateCommContext`](#updatecommcontext) | 累加上一轮已处理的 Token 数，按来源卡和专家划分本轮输入。 |
| [`UpdateMmadContext`](#updatemmadcontext) | 按本地专家和来源卡更新矩阵乘范围。 |
| [`Begin`](#begin) | 取得当前核的起始迭代位置。 |
| [`GetBlockOffset`](#getblockoffset) | 按当前迭代位置计算块起始偏移。 |
| [`GetRemapperA`](#getremappera) | 生成左矩阵 A 的坐标映射。 |
| [`GetRemapperC`](#getremapperc) | 生成输出矩阵 C 的坐标映射。 |
| [`RemapActualBlockShape`](#remapactualblockshape) | 结合源和目标的边界，得到可安全处理的块大小。 |
| [`Iter::Next`](#iternext) | 推进到当前核的下一个任务。 |
| [`Iter::End`](#iterend) | 判断当前核是否已完成本轮任务。 |
| [`RemapperA::operator()`](#remapperaoperator) | 将计算块映射到来源卡的输入分片。 |
| [`RemapperC::operator()`](#remappercoperator) | 将计算块映射到本地输出矩阵。 |
| [`RemapperA::GetResidueShape`](#remapperagetresidueshape) | 返回当前块起点之后的剩余形状。 |
| [`RemapperC::GetResidueShape`](#remappercgetresidueshape) | 返回当前块起点之后的剩余形状。 |

## 模板参数

### [`BlockMmadSchedulerAllToAllVAllGather`](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L27)

```cpp
template <class MoeConstraints_ = DefaultMoeConstraints>
struct BlockMmadSchedulerAllToAllVAllGather;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `MoeConstraints_` | `class = DefaultMoeConstraints` | 专家并行、张量并行和本地专家数的容量限制。 |

## 接口说明

### `BlockMmadSchedulerAllToAllVAllGather`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L55](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L55) · [L58](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L58)

### 功能说明

根据各专家的 Token 数计算通信轮数和输出行偏移。

### 函数原型

```cpp
CATLASS_DEVICE BlockMmadSchedulerAllToAllVAllGather() = default;
CATLASS_DEVICE BlockMmadSchedulerAllToAllVAllGather(
    ProblemShape const& problemShape_, uint32_t commShapeM_, MatrixCoord const& blockShapeMN_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | 提供矩阵的 N、K 维长度、各卡的专家分布和 Token 数。 |
| `commShapeM_` | `uint32_t` | 每轮与单个对端通信的最大 Token 数，须大于 0。 |
| `blockShapeMN_` | `MatrixCoord const&` | 计算块的 `[M, N]`（二维，每维 `uint32_t`），每块覆盖完整 K 维。 |

### 约束说明

矩阵分块和每轮通信粒度须为正。专家数与卡数不得超过 `MoeConstraints_` 设定的上限。

### 调用示例

```cpp
// 按每轮接收的行数确定专家输入任务。
using Scheduler = Catccos::DGemm::Block::BlockMmadSchedulerAllToAllVAllGather<>;
Scheduler scheduler(problemShape, commShapeM, blockShapeMN);
```

### `GetCommLoops`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L93](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L93)

### 功能说明

返回完成当前问题所需的通信轮数。

### 函数原型

```cpp
CATLASS_DEVICE uint32_t GetCommLoops() const;
```

### 参数说明

无显式参数。

### 约束说明

用有效问题形状构造后再查询。各轮编号从 0 开始。

### 调用示例

```cpp
// 取得外层通信循环次数。
auto rounds = scheduler.GetCommLoops();
```

### `UpdateCommContext`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L96](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L96)

### 功能说明

累加上一轮已处理的 Token 数，按来源卡和专家划分本轮输入。

### 函数原型

```cpp
CATLASS_DEVICE void UpdateCommContext(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

`commIdx` 必须小于 `GetCommLoops()`。切换轮次后需重新设置专家上下文。

### 调用示例

```cpp
// 开始新一轮通信，更新本轮处理的 Token 范围。
scheduler.UpdateCommContext(commIdx);
```

### `UpdateMmadContext`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L117](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L117)

### 功能说明

按本地专家和来源卡更新矩阵乘范围。

### 函数原型

```cpp
CATLASS_DEVICE void UpdateMmadContext(uint32_t localExpertIdx, uint32_t srcRankIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `localExpertIdx` | `uint32_t` | 当前卡上的专家编号，从 0 开始。 |
| `srcRankIdx` | `uint32_t` | 发送当前输入分片的来源卡编号，从 0 开始。 |

### 约束说明

先更新通信轮次。专家编号和来源卡号均从 0 开始。

### 调用示例

```cpp
// 选择本轮由指定来源送给当前专家的数据。
scheduler.UpdateMmadContext(localExpertIdx, srcRankIdx);
```

### `Begin`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L146](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L146)

### 功能说明

返回当前核的迭代器。首次调用时，任务号从 `AscendC::GetBlockIdx()` 开始。每次处理前先调用 `End()`，处理后调用 `Next()`。

### 函数原型

```cpp
CATLASS_DEVICE Iter Begin();
```

### 参数说明

无显式参数。

### 约束说明

先选择当前轮次和专家。可能没有分配到任务，取坐标前先检查 `End()`。

### 调用示例

```cpp
// 初始化本核的任务迭代器。
auto iter = scheduler.Begin();
```

### `GetBlockOffset`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L154](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L154)

### 功能说明

按当前迭代位置计算块起始偏移。

返回值为 `[m, n, k]`，三维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE GemmCoord GetBlockOffset(Iter const& iter) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `iter` | `Iter const&` | 由调度器返回的当前位置，按同一调度器的顺序推进。 |

### 约束说明

仅当 `iter.End()` 返回 `false` 时才能取起点。

### 调用示例

```cpp
// 将本核当前任务号换算为各维起始偏移。
auto blockOffset = scheduler.GetBlockOffset(iter);
```

### `GetRemapperA`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L182](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L182)

### 功能说明

生成左矩阵 A 的坐标映射。

### 函数原型

```cpp
CATLASS_DEVICE const RemapperA GetRemapperA(
    uint32_t commIdx, uint32_t localExpertIdx, uint32_t srcRankIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |
| `localExpertIdx` | `uint32_t` | 当前卡上的专家编号，从 0 开始。 |
| `srcRankIdx` | `uint32_t` | 发送当前输入分片的来源卡编号，从 0 开始。 |

### 约束说明

先更新当前通信轮和专家上下文。映射器引用调度器，只在该上下文内使用。

### 调用示例

```cpp
// 为本轮输入 A取得坐标映射。
auto remapperA = scheduler.GetRemapperA(commIdx, localExpertIdx, srcRankIdx);
```

### `GetRemapperC`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L210](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L210)

### 功能说明

生成输出矩阵 C 的坐标映射。

### 函数原型

```cpp
CATLASS_DEVICE const RemapperC GetRemapperC(
    uint32_t commIdx, uint32_t localExpertIdx, uint32_t srcRankIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |
| `localExpertIdx` | `uint32_t` | 当前卡上的专家编号，从 0 开始。 |
| `srcRankIdx` | `uint32_t` | 发送当前输入分片的来源卡编号，从 0 开始。 |

### 约束说明

先更新当前通信轮和专家上下文。映射器引用调度器，只在该上下文内使用。

### 调用示例

```cpp
// 为本轮结果 C取得坐标映射。
auto remapperC = scheduler.GetRemapperC(commIdx, localExpertIdx, srcRankIdx);
```

### `RemapActualBlockShape`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L216](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L216)

### 功能说明

结合源和目标的边界，得到可安全处理的块大小。

返回值为 `[m, n, k]`，三维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE GemmCoord RemapActualBlockShape(
    GemmCoord const& blockOffset, RemapperA const& remapperA, RemapperC const& remapperC) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。以元素为单位的块起点，区分输入和输出坐标系。 |
| `remapperA` | `RemapperA const&` | 左矩阵 A 的坐标映射，用于取得当前块的剩余形状。 |
| `remapperC` | `RemapperC const&` | 结果矩阵 C 的坐标映射，用于取得当前块的剩余形状。 |

### 约束说明

两个映射器必须来自同一轮和同一专家。偏移和映射器对应的块须一致。

### 调用示例

```cpp
// 按可读输入和可写输出范围裁剪当前块。
auto actual = scheduler.RemapActualBlockShape(blockOffset, remapperA, remapperC);
```

### `Iter::Next`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L133](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L133)

### 功能说明

将 `taskIdx` 增加 `AscendC::GetBlockNum()`，跳到分配给当前核的下一个任务。

### 函数原型

```cpp
CATLASS_DEVICE void Next();
```

### 参数说明

无显式参数。

### 约束说明

一次按 `AscendC::GetBlockNum()` 前进，每处理完一个有效任务调用一次。

### 调用示例

```cpp
// 跳到分配给本核的下一个任务。
iter.Next();
```

### `Iter::End`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L136](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L136)

### 功能说明

当 `taskIdx >= coreLoops` 时返回 `true`，并将 `taskIdx - coreLoops` 记为下次 `Begin()` 的起点。否则返回 `false`。

### 函数原型

```cpp
CATLASS_DEVICE bool End();
```

### 参数说明

无显式参数。

### 约束说明

到达末尾时会更新调度器的下一组起始任务号，保留循环末尾的检查。

### 调用示例

```cpp
// 仅为当前核未完成的任务计算偏移。
for (auto iter = scheduler.Begin(); !iter.End(); iter.Next()) {
    auto offset = scheduler.GetBlockOffset(iter);
}
```

### `RemapperA::operator()`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L168](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L168)

### 功能说明

对 `blockOffset = [m, n, k]`，返回 `[m + tokenOffset, k, srcRankIdx]`。`tokenOffset` 是当前专家在本轮接收区的起始行。

### 函数原型

```cpp
CATLASS_DEVICE DistMatrixCoord operator()(GemmCoord const& blockOffset) const;
```

### 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。当前块在各维的起点。 |

### 约束说明

先更新当前通信轮和专家上下文。映射器引用调度器，只在该上下文内使用。

### 调用示例

```cpp
// 把计算块偏移转换为输入 A 的寻址坐标。
auto coordA = remapperA(blockOffset);
```

### `RemapperC::operator()`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L195](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L195)

### 功能说明

对 `blockOffset = [m, n, k]`，返回 `[m + outputOffset + inGroupOffset, n]`。两项偏移分别为该专家、来源卡对应的输出起始行和前几轮已处理的行数。

### 函数原型

```cpp
CATLASS_DEVICE MatrixCoord operator()(GemmCoord const& blockOffset) const;
```

### 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。当前块在各维的起点。 |

### 约束说明

先更新当前通信轮和专家上下文。映射器引用调度器，只在该上下文内使用。

### 调用示例

```cpp
// 把计算块偏移转换为输出 C 的寻址坐标。
auto coordC = remapperC(blockOffset);
```

### `RemapperA::GetResidueShape`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L175](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L175)

### 功能说明

从当前矩阵乘的 `[M, N, K]` 各分量中减去 `blockOffset` 的对应分量，负值截为 0。

### 函数原型

```cpp
CATLASS_DEVICE GemmCoord GetResidueShape(GemmCoord const& blockOffset) const;
```

### 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。当前块在各维的起点。 |

### 约束说明

传入当前计算块的起点。返回剩余范围，实际搬运仍需与分块大小取较小值。

### 调用示例

```cpp
// 计算从当前块开始还可访问的行、列和 K 维长度。
auto remain = remapperA.GetResidueShape(blockOffset);
```

### `RemapperC::GetResidueShape`

**源码** [`block_scheduler_alltoallv_allgather.hpp` L203](../../../../../include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp#L203)

### 功能说明

从当前矩阵乘的 `[M, N, K]` 各分量中减去 `blockOffset` 的对应分量，负值截为 0。

### 函数原型

```cpp
CATLASS_DEVICE GemmCoord GetResidueShape(GemmCoord const& blockOffset) const;
```

### 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `blockOffset` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。当前块在各维的起点。 |

### 约束说明

传入当前计算块的起点。返回剩余范围，实际搬运仍需与分块大小取较小值。

### 调用示例

```cpp
// 计算从当前块开始还可访问的行、列和 K 维长度。
auto remain = remapperC.GetResidueShape(blockOffset);
```

## 样例与源码

- [`alltoallv_grouped_matmul`](../../../../../examples/alltoallv_grouped_matmul/README.md) · [`alltoallv_grouped_matmul_device.h`](../../../../../examples/alltoallv_grouped_matmul/alltoallv_grouped_matmul_device.h)
- [`ascend950_alltoallv_grouped_matmul`](../../../../../examples/ascend950_alltoallv_grouped_matmul/README.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp8_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp8_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/ascend950_fp8_mx_alltoallv_grouped_matmul_device.h)

直接依赖　[专家并行问题形状](../alltoallv_allgather_problem_shape.md)
