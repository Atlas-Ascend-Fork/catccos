# BlockCommSchedulerAllToAllVAllGather

[English](../../../../en/api/comm/block/comm_block_scheduler_alltoallv_allgather.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

AllToAllV Grouped MatMul 算子的 Block 层通信调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。

适用算子　AllToAllV Grouped MatMul　·　模型类型　MoE

**继承关系** `BlockCommSchedulerAllToAllVAllGather` 是类模板。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockCommSchedulerAllToAllVAllGather`](#blockcommscheduleralltoallvallgather) | 根据各专家的 Token 数计算每卡收发范围及所需的通信轮数。 |
| [`GetCommLoops`](#getcommloops) | 返回完成当前问题所需的通信轮数。 |
| [`GetReceiveBlocks`](#getreceiveblocks) | 返回本轮从指定来源卡接收的通信块数。 |
| [`GetActualReceiveAccum`](#getactualreceiveaccum) | 返回本轮从所有来源卡接收的通信块数之和。 |
| [`GetCoreLoops`](#getcoreloops) | 返回每轮任务数上限，与轮次无关。尾块须再按有效行数裁剪。 |
| [`Begin`](#begin) | 返回本轮的任务迭代器。 |
| [`GetBlockOffset`](#getblockoffset) | 将任务号或迭代位置换算成当前块在矩阵中的偏移。 |
| [`GetRemapperSrc`](#getremappersrc) | 生成源矩阵的坐标映射。 |
| [`RemapActualBlockShape`](#remapactualblockshape) | 结合源和目标的边界，得到可安全处理的块大小。 |

## 模板参数

```cpp
template <class MoeConstraints_ = DGemm::DefaultMoeConstraints>
struct BlockCommSchedulerAllToAllVAllGather;
```

### [`BlockCommSchedulerAllToAllVAllGather`](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L28)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `MoeConstraints_` | `class = DGemm::DefaultMoeConstraints` | 专家并行、张量并行和本地专家数的容量限制。 |

## 接口说明

### `BlockCommSchedulerAllToAllVAllGather`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L49](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L49) · `Catccos::Comm::Block`

### 功能说明

根据各专家的 Token 数计算每卡收发范围及所需的通信轮数。

### 函数原型

```cpp
BlockCommSchedulerAllToAllVAllGather(
    ProblemShape const& problemShape_, uint32_t commShapeM_, MatrixCoord const& blockShape_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `commShapeM_` | `uint32_t` | 本轮通信或接收窗口的行数。 |
| `blockShape_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |

### 约束说明

`commShapeM` 和通信块行列数均须为正。专家数和卡数须在 `MoeConstraints_` 的容量范围内。

### 调用示例

```cpp
// 按每个专家的 Token 数规划分批交换。
BlockCommScheduler scheduler(problemShape, commShapeM, blockShape);
```

### `GetCommLoops`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L79](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L79) · `Catccos::Comm::Block`

### 功能说明

返回完成当前问题所需的通信轮数。

### 函数原型

```cpp
uint32_t GetCommLoops() const;
```

### 参数说明

无显式参数。

### 约束说明

取各目的发送轮数和各来源接收轮数的最大值。收发均为空时返回 0。

### 调用示例

```cpp
// 取得本卡参与变长交换的轮次上限。
auto rounds = scheduler.GetCommLoops();
```

### `GetReceiveBlocks`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L82](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L82) · `Catccos::Comm::Block`

### 功能说明

返回本轮从指定来源卡接收的通信块数。

### 函数原型

```cpp
uint32_t GetReceiveBlocks(uint32_t commIdx, uint32_t srcRankIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |
| `srcRankIdx` | `uint32_t` | 来源卡号，从 0 开始。 |

### 约束说明

`srcRankIdx` 须在当前通信域内。该来源的行已全部收完时返回 0。

### 调用示例

```cpp
// 对指定来源累计应收到的块数。
auto blocks = scheduler.GetReceiveBlocks(commIdx, srcRankIdx);
```

### `GetActualReceiveAccum`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L90](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L90) · `Catccos::Comm::Block`

### 功能说明

返回本轮从所有来源卡接收的通信块数之和。

### 函数原型

```cpp
uint32_t GetActualReceiveAccum(uint32_t commIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

只统计这一轮。需要跨轮累计值时，调用方逐轮相加。

### 调用示例

```cpp
// 同步核按本轮各来源的有效块数设置等待目标。
auto expected = scheduler.GetActualReceiveAccum(commIdx);
```

### `GetCoreLoops`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L100](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L100) · `Catccos::Comm::Block`

### 功能说明

返回每轮任务数上限，与轮次无关。尾块须再按有效行数裁剪。

### 函数原型

```cpp
uint32_t GetCoreLoops(uint32_t commIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

按完整窗口计算任务上限。实际发送前还须调用 `RemapActualBlockShape` 排除空块。

### 调用示例

```cpp
// 查看这一轮覆盖的候选通信块数。
auto tasks = scheduler.GetCoreLoops(commIdx);
```

### `Begin`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L118](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L118) · `Catccos::Comm::Block`

### 功能说明

返回的 [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L106) 记录任务号和遍历上限。每次 `Next()` 将任务号增加 `GetBlockNum()`。当子核编号为 1 或任务号达到上限时，`End()` 返回 `true`。

### 函数原型

```cpp
Iter Begin(uint32_t commIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

仅子核 0 参与。先用 `End()` 检查是否有任务，再读取当前块。

### 调用示例

```cpp
// 各 AIV 核按步长领取本轮任务。
for (auto it = scheduler.Begin(commIdx); !it.End(); it.Next()) {
    auto offset = scheduler.GetBlockOffset(it);
}
```

### `GetBlockOffset`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L125](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L125) · `Catccos::Comm::Block`

### 功能说明

将任务号或迭代位置换算成当前块在矩阵中的偏移。

### 函数原型

```cpp
SymmMatrixCoord GetBlockOffset(Iter const& iter) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `iter` | `Iter const&` | 由调度器返回的当前位置，按同一调度器的顺序推进。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

传入本轮尚未结束的迭代器。结果含行、列偏移及源、目的卡号。

### 调用示例

```cpp
// 从当前任务拿到通信区内的块起点和卡号。
auto offset = scheduler.GetBlockOffset(it);
```

### `GetRemapperSrc`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L162](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L162) · `Catccos::Comm::Block`

### 功能说明

生成源矩阵的坐标映射。

### 函数原型

```cpp
const RemapperSrc GetRemapperSrc(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

映射引用调度器并记录本轮轮号，使用期间调度器须保持有效。

### 调用示例

```cpp
// 将对端分片中的相对偏移还原到本卡输入。
auto remapperSrc = scheduler.GetRemapperSrc(commIdx);
auto src = remapperSrc(offset);
```

### `RemapActualBlockShape`

**源码** [`comm_block_scheduler_alltoallv_allgather.hpp` L165](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp#L165) · `Catccos::Comm::Block`

### 功能说明

结合源和目标的边界，得到可安全处理的块大小。

### 函数原型

```cpp
MatrixCoord RemapActualBlockShape(SymmMatrixCoord const& blockOffset, RemapperSrc const& remapperSrc) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `SymmMatrixCoord const&` | `[row, column, local, remote]`，四维，每维 `uint32_t`。前两维为块起点的行列偏移，后两维为本卡和对端卡号。 |
| `remapperSrc` | `RemapperSrc const&` | 对应矩阵的坐标映射，描述分片的起点和范围。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

传入同一轮的块偏移与源映射。某一维为 0 时跳过该任务。

### 调用示例

```cpp
// 只搬运当前目的卡尚有 Token 的行。
auto shape = scheduler.RemapActualBlockShape(offset, remapperSrc);
```

## 样例与源码

- [`alltoallv_grouped_matmul`](../../../../../examples/alltoallv_grouped_matmul/README.md) · [`alltoallv_grouped_matmul_device.h`](../../../../../examples/alltoallv_grouped_matmul/alltoallv_grouped_matmul_device.h)
- [`ascend950_alltoallv_grouped_matmul`](../../../../../examples/ascend950_alltoallv_grouped_matmul/README.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h)
- [`ascend950_fp8_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp8_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/ascend950_fp8_mx_alltoallv_grouped_matmul_device.h)

直接依赖　[专家并行问题形状](../../dgemm/alltoallv_allgather_problem_shape.md)
