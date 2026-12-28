# BlockCommSchedulerReduceScatterAllToAllV

[English](../../../../en/api/comm/block/comm_block_scheduler_reducescatter_alltoallv.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Grouped MatMul AllToAllV 算子的 Block 层通信调度实现，适用于 Atlas A2 / Atlas A3、Ascend 950PR&950DT 系列产品 平台。

适用算子　Grouped MatMul AllToAllV　·　模型类型　MoE

**继承关系** `BlockCommSchedulerReduceScatterAllToAllV` 是类模板。`Params` 是 `ParamsBase<IsDynamic>` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockCommSchedulerReduceScatterAllToAllV`](#blockcommschedulerreducescatteralltoallv) | 按专家的 Token 数计算矩阵乘块数，划分归约和变长交换的轮次。 |
| [`GetCommLoops`](#getcommloops) | 返回完成当前问题所需的通信轮数。 |
| [`UpdateCommContext`](#updatecommcontext) | 设置当前轮次的通信范围和分块信息。 |
| [`UpdateLocalExpertContext`](#updatelocalexpertcontext) | 切换本地专家，重新计算其任务范围。 |
| [`GetActualReceiveAccum`](#getactualreceiveaccum) | 返回本轮仍有待接收数据的卡数，即 `outputSplitBlock[rankIdx] > commContext.commOffset` 的卡数。 |
| [`Begin`](#begin) | 返回本轮的任务迭代器。 |
| [`GetBlockOffset`](#getblockoffset) | 将任务号或迭代位置换算成当前块在矩阵中的偏移。 |
| [`GetSwizzleBlockOffset`](#getswizzleblockoffset) | 取得重排后的通信块偏移。 |
| [`GetRemapperDst`](#getremapperdst) | 生成目标矩阵的坐标映射。 |
| [`RemapActualBlockShape`](#remapactualblockshape) | 结合源和目标的边界，得到可安全处理的块大小。 |

## 模板参数

```cpp
template <
    class MoeConstraints_ = DGemm::DefaultMoeConstraints, bool IsDynamic_ = true, class CoreSplit_ = void,
    uint32_t SWIZZLE_DIRECTION_ = 0, bool IS_DETERMINISTIC_ = false>
struct BlockCommSchedulerReduceScatterAllToAllV;
```

### [`BlockCommSchedulerReduceScatterAllToAllV`](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L29)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `MoeConstraints_` | `class = DGemm::DefaultMoeConstraints` | 专家并行、张量并行和本地专家数的容量限制。 |
| `IsDynamic_` | `bool = true` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `CoreSplit_` | `class = void` | 静态分核类型，`ToCoord()` 返回 `[数据维核数, 卡维核数]`，两维均为 `uint32_t`。 |
| `SWIZZLE_DIRECTION_` | `uint32_t = 0` | 通信块遍历方向，决定任务号到块坐标的映射。 |
| `IS_DETERMINISTIC_` | `bool = false` | 是否按确定性顺序执行归约。启用时 `SWIZZLE_DIRECTION_` 必须为 0。 |

## 运行参数

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L91)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。各方向参与处理的核数。 |

## 接口说明

### `BlockCommSchedulerReduceScatterAllToAllV`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L112](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L112) · `Catccos::CommEpilogue::Block`

### 功能说明

按专家的 Token 数计算矩阵乘块数，划分归约和变长交换的轮次。

### 函数原型

```cpp
BlockCommSchedulerReduceScatterAllToAllV(
    ProblemShape const& problemShape_, uint32_t blockPerCommInRank_, uint32_t srcEpIdx_,
    MatrixCoord const& mmadBlockShape_, MatrixCoord const& commBlockShape_, MatrixCoord const& coreSplit_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape_` | `ProblemShape const&` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `blockPerCommInRank_` | `uint32_t` | 单卡每轮最多处理的矩阵乘块数，须大于 0。 |
| `srcEpIdx_` | `uint32_t` | 来源专家并行分组内的索引。 |
| `mmadBlockShape_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `commBlockShape_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `coreSplit_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。各方向参与处理的核数。 |

### 约束说明

每轮块数、分块大小和分核维度均须为正，确定性模式的 `SWIZZLE_DIRECTION_` 必须为 0。

### 调用示例

```cpp
// 为一条来源 EP 路径初始化归约和变长交换。
BlockCommScheduler scheduler(problemShape, blockPerCommInRank, srcEpIdx,
                             mmadBlockShape, commBlockShape, coreSplit);
```

### `GetCommLoops`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L168](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L168) · `Catccos::CommEpilogue::Block`

### 功能说明

返回完成当前问题所需的通信轮数。

### 函数原型

```cpp
uint32_t GetCommLoops() const;
```

### 参数说明

无显式参数。

### 约束说明

结果按矩阵乘输出块统计，不能用输入 Token 数直接代替。

### 调用示例

```cpp
// 取得本次归约与交换的轮数。
auto rounds = scheduler.GetCommLoops();
```

### `UpdateCommContext`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L171](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L171) · `Catccos::CommEpilogue::Block`

### 功能说明

设置当前轮次的通信范围和分块信息。

### 函数原型

```cpp
void UpdateCommContext(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

`commIdx` 从 0 开始。每轮遍历块、读取接收计数前先更新一次。

### 调用示例

```cpp
// 切换到下一轮，重新计算剩余的有效行数。
scheduler.UpdateCommContext(commIdx);
```

### `UpdateLocalExpertContext`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L181](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L181) · `Catccos::CommEpilogue::Block`

### 功能说明

切换本地专家，重新计算其任务范围。

### 函数原型

```cpp
void UpdateLocalExpertContext(MatrixCoord const& blockOffset);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。以元素为单位的块起点，区分输入和输出坐标系。 |

### 约束说明

按递增的矩阵乘块序号更新，内部专家游标只向前移动。空块或越界偏移应先跳过。

### 调用示例

```cpp
// 为待归约的块定位所属的本地专家。
scheduler.UpdateLocalExpertContext(offset);
```

### `GetActualReceiveAccum`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L195](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L195) · `Catccos::CommEpilogue::Block`

### 功能说明

返回本轮仍有待接收数据的卡数，即 `outputSplitBlock[rankIdx] > commContext.commOffset` 的卡数。

### 函数原型

```cpp
uint32_t GetActualReceiveAccum() const;
```

### 参数说明

无显式参数。

### 约束说明

先更新通信轮次。该值是仍有数据要发送的来源卡数。

### 调用示例

```cpp
// 本轮只等待有数据的来源卡。
auto activeSources = scheduler.GetActualReceiveAccum();
```

### `Begin`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L218](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L218) · `Catccos::CommEpilogue::Block`

### 功能说明

返回的 [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L206) 记录任务号和遍历上限。从任务 0 开始，每次 `Next()` 将任务号加 1，到达本轮任务上限后 `End()` 返回 `true`。

### 函数原型

```cpp
Iter Begin() const;
```

### 参数说明

无显式参数。

### 约束说明

初始任务号为 0，遍历上限可能包含补齐任务。先检查迭代器是否已结束。

### 调用示例

```cpp
// 从当前轮的第一个候选块开始。
auto it = scheduler.Begin();
```

### `GetBlockOffset`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L221](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L221) · `Catccos::CommEpilogue::Block`

### 功能说明

将任务号或迭代位置换算成当前块在矩阵中的偏移。

### 函数原型

```cpp
MatrixCoord GetBlockOffset(Iter const& iter) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `iter` | `Iter const&` | 由调度器返回的当前位置，按同一调度器的顺序推进。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

传入未结束的迭代器。该接口按线性顺序定位，使用分核走位时改调 `GetSwizzleBlockOffset`。

### 调用示例

```cpp
// 依次遍历行列块。
auto offset = scheduler.GetBlockOffset(it);
```

### `GetSwizzleBlockOffset`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L230](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L230) · `Catccos::CommEpilogue::Block`

### 功能说明

取得重排后的通信块偏移。

### 函数原型

```cpp
MatrixCoord GetSwizzleBlockOffset(Iter const& iter) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `iter` | `Iter const&` | 由调度器返回的当前位置，按同一调度器的顺序推进。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

确定性调度下须排除偏移为 `[UINT_MAX, UINT_MAX]` 的补齐块。

### 调用示例

```cpp
// 按分核方向计算本轮块起点。
auto offset = scheduler.GetSwizzleBlockOffset(it);
```

### `GetRemapperDst`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L278](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L278) · `Catccos::CommEpilogue::Block`

### 功能说明

生成目标矩阵的坐标映射。

### 函数原型

```cpp
RemapperDst GetRemapperDst();
```

### 参数说明

无显式参数。

### 约束说明

返回的映射器引用调度器。对偏移做映射前先更新当前专家上下文。

### 调用示例

```cpp
// 将专家内的块偏移换算为目标矩阵位置。
auto remapperDst = scheduler.GetRemapperDst();
scheduler.UpdateLocalExpertContext(offset);
auto dst = remapperDst(offset);
```

### `RemapActualBlockShape`

**源码** [`comm_block_scheduler_reducescatter_alltoallv.hpp` L281](../../../../../include/catccos/comm/block/comm_block_scheduler_reducescatter_alltoallv.hpp#L281) · `Catccos::CommEpilogue::Block`

### 功能说明

结合源和目标的边界，得到可安全处理的块大小。

### 函数原型

```cpp
MatrixCoord RemapActualBlockShape(MatrixCoord const& blockOffset, RemapperDst& remapperDst) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。以元素为单位的块起点，区分输入和输出坐标系。 |
| `remapperDst` | `RemapperDst&` | 对应矩阵的坐标映射，描述分片的起点和范围。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

按当前通信窗口的剩余范围裁剪。须先更新通信上下文，并使用同一调度器的目标映射。

### 调用示例

```cpp
// 最后一轮按剩余行数缩小搬运范围。
auto shape = scheduler.RemapActualBlockShape(offset, remapperDst);
```

## 样例与源码

- [`ascend950_fp4_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README.md) · [`ascend950_fp4_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/ascend950_fp4_mx_grouped_matmul_alltoallv_device.h)
- [`ascend950_fp8_mx_grouped_matmul_alltoallv`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README.md) · [`ascend950_fp8_mx_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/ascend950_fp8_mx_grouped_matmul_alltoallv_device.h)
- [`ascend950_grouped_matmul_alltoallv`](../../../../../examples/ascend950_grouped_matmul_alltoallv/README.md) · [`ascend950_grouped_matmul_alltoallv_device.h`](../../../../../examples/ascend950_grouped_matmul_alltoallv/ascend950_grouped_matmul_alltoallv_device.h)
- [`grouped_matmul_alltoallv`](../../../../../examples/grouped_matmul_alltoallv/README.md) · [`grouped_matmul_alltoallv_device.h`](../../../../../examples/grouped_matmul_alltoallv/grouped_matmul_alltoallv_device.h)
- [`grouped_matmul_alltoallv_tla`](../../../../../examples/grouped_matmul_alltoallv_tla/README.md) · [`grouped_matmul_alltoallv_tla_device.h`](../../../../../examples/grouped_matmul_alltoallv_tla/grouped_matmul_alltoallv_tla_device.h)

直接依赖　[专家并行问题形状](../../dgemm/alltoallv_allgather_problem_shape.md)
