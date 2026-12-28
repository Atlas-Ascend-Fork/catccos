# BlockCommSchedulerReduceScatter

[English](../../../../en/api/comm/block/comm_block_scheduler_reduce_scatter.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，分配归约分散任务并计算输出偏移。

适用算子　MatMul ReduceScatter、MatMul AllToAll　·　模型类型　Dense

**继承关系** `BlockCommSchedulerReduceScatter` 是类模板。`Params` 是 `ParamsBase<IsDynamic>` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockCommSchedulerReduceScatter`](#blockcommschedulerreducescatter) | 根据矩阵乘分块、通信分块与分核方式规划各轮归约分散任务。 |
| [`GetRealCores`](#getrealcores) | 计算实际参与通信的核数。 |
| [`Begin`](#begin) | 返回本轮的任务迭代器。 |
| [`GetCommLoops`](#getcommloops) | 返回完成当前问题所需的通信轮数。 |
| [`GetBlockOffset`](#getblockoffset) | 将任务号或迭代位置换算成当前块在矩阵中的偏移。 |
| [`GetRemapperDst`](#getremapperdst) | 生成目标矩阵的坐标映射。 |
| [`RemapActualBlockShape`](#remapactualblockshape) | 结合源和目标的边界，得到可安全处理的块大小。 |

## 模板参数

```cpp
template <
    bool IsDynamic_, class CoreSplit_, uint32_t SWIZZLE_DIRECTION_ = 0, bool IS_DETERMINISTIC_ = false,
    uint32_t MMAD_SWIZZLE_OFFSET_ = 1, uint32_t MMAD_SWIZZLE_DIRECTION_ = 0>
struct BlockCommSchedulerReduceScatter;
```

### [`BlockCommSchedulerReduceScatter`](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L28)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `CoreSplit_` | `class` | 静态分核类型，`ToCoord()` 返回 `[数据维核数, 卡维核数]`，两维均为 `uint32_t`。 |
| `SWIZZLE_DIRECTION_` | `uint32_t = 0` | 通信块遍历方向，决定任务号到块坐标的映射。 |
| `IS_DETERMINISTIC_` | `bool = false` | 是否按确定性顺序执行归约。启用时 `SWIZZLE_DIRECTION_` 必须为 0。 |
| `MMAD_SWIZZLE_OFFSET_` | `uint32_t = 1` | 每次成组遍历的块数，影响相邻核访问矩阵的位置。 |
| `MMAD_SWIZZLE_DIRECTION_` | `uint32_t = 0` | 矩阵乘块遍历方向，用于换算归约结果的目标坐标。 |

## 运行参数

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L88)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。各方向参与处理的核数。 |

## 接口说明

### `BlockCommSchedulerReduceScatter`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L109](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L109) · `Catccos::Comm::Block`

### 功能说明

根据矩阵乘分块、通信分块与分核方式规划各轮归约分散任务。

### 函数原型

```cpp
BlockCommSchedulerReduceScatter(
    MatrixCoord const& blockShapeInRank_, MatrixCoord const& coreSplit_, uint32_t const rankSize_,
    uint32_t const rankIdx_, uint32_t blockPerCommInRank_, MmadInfo const& mmadInfo_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShapeInRank_` | `MatrixCoord const&` | `[行数, 列数]`，二维，每维 `uint32_t`。单卡通信块形状，以元素为单位。 |
| `coreSplit_` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。各方向参与处理的核数。 |
| `rankSize_` | `uint32_t const` | 总卡数，即 RankSize。 |
| `rankIdx_` | `uint32_t const` | 本卡在当前通信组内的编号，从 0 开始。 |
| `blockPerCommInRank_` | `uint32_t` | 单卡每轮最多处理的矩阵乘块数，须大于 0。 |
| `mmadInfo_` | `MmadInfo const&` | 矩阵乘问题形状、计算块形状及 M、N 方向的块数，见 [MmadInfo](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L43)。 |

### 约束说明

分块尺寸、分核两维和 `blockPerCommInRank` 必须大于 0。确定性调度仅支持 `SWIZZLE_DIRECTION_ = 0`。

### 调用示例

```cpp
// 在矩阵乘结果上按通信块和卡号安排 ReduceScatter。
BlockCommScheduler scheduler(blockShapeInRank, coreSplit, rankSize, rankIdx, blockPerCommInRank, mmadInfo);
```

### `GetRealCores`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L126](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L126) · `Catccos::Comm::Block`

### 功能说明

计算实际参与通信的核数。

### 函数原型

```cpp
uint32_t GetRealCores() const;
```

### 参数说明

无显式参数。

### 约束说明

结果为分核配置两维的乘积，实际参与者由 `Begin` 过滤。

### 调用示例

```cpp
// 查询本轮按任务步长分配的核数。
auto workers = scheduler.GetRealCores();
```

### `Begin`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L141](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L141) · `Catccos::Comm::Block`

### 功能说明

返回的 [Iter](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L128) 记录任务号和遍历上限。每次 `Next()` 将任务号增加 `GetRealCores()`。仅编号为 0 的子核参加调度，未参与的核和已遍历全部任务的核调用 `End()` 时返回 `true`。

### 函数原型

```cpp
Iter Begin(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

每轮开始时更新网格。只有子核 0 且核号落在分核范围内时，迭代器才有任务。

### 调用示例

```cpp
// 在第 commIdx 轮定位本核负责的首个块。
auto it = scheduler.Begin(commIdx);
```

### `GetCommLoops`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L160](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L160) · `Catccos::Comm::Block`

### 功能说明

返回完成当前问题所需的通信轮数。

### 函数原型

```cpp
uint32_t GetCommLoops() const;
```

### 参数说明

无显式参数。

### 约束说明

轮数按矩阵乘的输出分块计算，同一轮的映射和迭代应共用轮号。

### 调用示例

```cpp
// 取得所有批次所需的通信轮数。
auto rounds = scheduler.GetCommLoops();
```

### `GetBlockOffset`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L163](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L163) · `Catccos::Comm::Block`

### 功能说明

将任务号或迭代位置换算成当前块在矩阵中的偏移。

### 函数原型

```cpp
SymmMatrixCoord GetBlockOffset(uint32_t taskIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `taskIdx` | `uint32_t` | 当前访问次序或待分配任务序号。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

先调用 `Begin`。补齐任务可能返回 `[UINT_MAX, UINT_MAX, rankIdx, rankSize]`，此时跳过。

### 调用示例

```cpp
// 从当前任务号还原对端卡号和块起点。
auto offset = scheduler.GetBlockOffset(it.taskIdx);
```

### `GetRemapperDst`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L218](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L218) · `Catccos::Comm::Block`

### 功能说明

生成目标矩阵的坐标映射。

### 函数原型

```cpp
const RemapperDst GetRemapperDst(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

### 约束说明

映射按轮创建。处理各个有效块前须调用 `UpdateMmadContext` 更新该块的矩阵乘位置。

### 调用示例

```cpp
// 同一通信窗口中定位矩阵乘结果的目标块。
auto remapperDst = scheduler.GetRemapperDst(commIdx);
remapperDst.UpdateMmadContext(offset);
```

### `RemapActualBlockShape`

**源码** [`comm_block_scheduler_reduce_scatter.hpp` L221](../../../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L221) · `Catccos::Comm::Block`

### 功能说明

结合源和目标的边界，得到可安全处理的块大小。

### 函数原型

```cpp
MatrixCoord RemapActualBlockShape(SymmMatrixCoord const& blockOffset, RemapperDst const& remapperDst) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `SymmMatrixCoord const&` | `[row, column, local, remote]`，四维，每维 `uint32_t`。前两维为块起点的行列偏移，后两维为本卡和对端卡号。 |
| `remapperDst` | `RemapperDst const&` | 对应矩阵的坐标映射，描述分片的起点和范围。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

须使用已对该块执行 `UpdateMmadContext` 的映射器，同时裁剪通信窗口和矩阵乘输出边界。

### 调用示例

```cpp
// 仅归约落在有效输出中的元素。
remapperDst.UpdateMmadContext(offset);
auto actual = scheduler.RemapActualBlockShape(offset, remapperDst);
```

## 样例与源码

- [`ascend950_fp4_mx_matmul_reduce_scatter`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/README.md) · [`ascend950_fp4_mx_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_fp4_mx_matmul_reduce_scatter/ascend950_fp4_mx_matmul_reduce_scatter_device.h)
- [`ascend950_matmul_alltoall`](../../../../../examples/ascend950_matmul_alltoall/README.md) · [`ascend950_matmul_alltoall_device.h`](../../../../../examples/ascend950_matmul_alltoall/ascend950_matmul_alltoall_device.h)
- [`ascend950_matmul_reduce_scatter`](../../../../../examples/ascend950_matmul_reduce_scatter/README.md) · [`ascend950_matmul_reduce_scatter_device.h`](../../../../../examples/ascend950_matmul_reduce_scatter/ascend950_matmul_reduce_scatter_device.h)
- [`ascend950_matmul_reduce_scatter_udma`](../../../../../examples/ascend950_matmul_reduce_scatter_udma/README.md) · [`ascend950_matmul_reduce_scatter_udma_device.h`](../../../../../examples/ascend950_matmul_reduce_scatter_udma/ascend950_matmul_reduce_scatter_udma_device.h)

更多调用场景见[算子清单](../../../operators.md)。
