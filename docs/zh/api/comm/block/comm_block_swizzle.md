# BlockCommSwizzle

[English](../../../../en/api/comm/block/comm_block_swizzle.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

根据核号和轮次确定对端卡号与待搬运的数据块。

适用算子　AllGather MatMul、Quant AllGather　·　模型类型　通用

[查看矩阵分块走位图](../../../design/swizzle.md)

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockCommSwizzle`](#blockcommswizzle) | 把通信任务编号映射到目标卡、块坐标和实际搬运范围。 |
| [`BlockSchedulerCopyGatherA`](#blockschedulercopygathera) | 将聚集 A 的拷贝任务按卡、行块和列块编号。 |

### BlockCommSwizzle · 12 个成员接口

| 接口名 | 描述 |
| --- | --- |
| [`ParamsBase<false>`](#blockcommswizzle-paramsbase-false) | 从模板类型取得固定分核形状。 |
| [`ParamsBase<false>::CoreSplit()`](#blockcommswizzle-paramsbase-false-coresplit) | 读取静态分核配置。 |
| [`ParamsBase<true>`](#blockcommswizzle-paramsbase-true) | 保存运行时指定的分核形状。 |
| [`ParamsBase<true>::CoreSplit()`](#blockcommswizzle-paramsbase-true-coresplit) | 读取动态分核配置。 |
| [`UpdateProblem()`](#blockcommswizzleupdateproblem) | 更新本轮形状并指定或推导各维的任务数。 |
| [`GetCoreLoop()`](#blockcommswizzlegetcoreloop) | 获取本轮所有核合计的任务数。 |
| [`GetRealCore()`](#blockcommswizzlegetrealcore) | 计算当前分核配置使用的核数。 |
| [`GetBlockCoord()`](#blockcommswizzlegetblockcoord) | 从任务号得到块的行号、列号和目标卡号。 |
| [`GetBlockOffset()`](#blockcommswizzlegetblockoffset) | 将卡维合并到行维，计算拼接矩阵中的块起点。 |
| [`GetBlockOffsetInRank()`](#blockcommswizzlegetblockoffsetinrank) | 计算块在单卡矩阵中的起始行和列。 |
| [`GetActualBlockShapeByOffset()`](#blockcommswizzlegetactualblockshapebyoffset) | 按卡内元素偏移裁剪末尾不足整块的行和列。 |
| [`GetActualBlockShape()`](#blockcommswizzlegetactualblockshape) | 按卡内块编号裁剪末尾不足整块的行和列。 |

### BlockSchedulerCopyGatherA · 5 个成员接口

| 接口名 | 描述 |
| --- | --- |
| [`GetCoreLoops()`](#blockschedulercopygatheragetcoreloops) | 计算全部卡的分块任务总数。 |
| [`GetBlockCoord()`](#blockschedulercopygatheragetblockcoord) | 由线性任务号还原块编号与来源卡。 |
| [`GetBlockOffset()`](#blockschedulercopygatheragetblockoffset) | 由线性任务号直接计算数据块起点。 |
| [`GetActualBlockShapeByOffset()`](#blockschedulercopygatheragetactualblockshapebyoffset) | 按起始偏移取得各维实际大小，处理尾块。 |
| [`GetActualBlockShape()`](#blockschedulercopygatheragetactualblockshape) | 按块编号取得各维实际大小，处理尾块。 |

## `BlockCommSwizzle`

**源码** [`comm_block_swizzle.hpp` L27](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L27) · [L75](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L75) · [L78](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L78) · [L92](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L92) · [L102](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L102) · 调度结构体 · `Catccos::Comm::Block`

### 功能说明

把通信任务编号映射到目标卡、块坐标和实际搬运范围。

**继承关系** 类模板，无显式基类。`Params` 是 `ParamsBase<IsDynamic>` 的别名。

### 函数原型

```cpp
template <
    bool IsDynamic_,
    class CoreSplit_,
    uint32_t SWIZZLE_DIRECTION_ = 0,
    bool IS_DETERMINISTIC_ = false>
struct BlockCommSwizzle {
    // 默认构造，须先设置分块与分核信息。
    BlockCommSwizzle();
    // 已知每卡块数时直接构造完整调度器。
    BlockCommSwizzle(
        DistMatrixCoord const& problemShape_,
        MatrixCoord const& blockShapeInRank_,
        MatrixCoord const& coreSplit_,
        MatrixCoord const& loopsInRank_);
    // 传入二维块和分核配置，再调用 UpdateProblem。
    BlockCommSwizzle(
        MatrixCoord const& blockShapeInRank_,
        MatrixCoord const& coreSplit_);
    // 传入三维块和分核配置，再调用 UpdateProblem。
    BlockCommSwizzle(DistMatrixCoord const& blockShape_, MatrixCoord const& coreSplit_);
};
```

### 参数说明

### 输入 每卡的矩阵大小、总卡数、通信块形状和分核方式

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `IsDynamic_` | `bool` | 按运行时或编译时配置选择 Params 的实现。 |
| `CoreSplit_` | `class` | 静态分核类型。ToCoord() 返回 [数据维核数, 卡维核数]（2 维，每维 uint32_t）。 |
| `SWIZZLE_DIRECTION_` | `uint32_t = 0` | 0 按卡内数据块分组，1 按卡维分组。确定性调度只支持 0。 |
| `IS_DETERMINISTIC_` | `bool = false` | 为 true 时改用 [总核数, 1] 分核，总核数为两个分量的乘积。每卡末尾补齐任务。 |

**构造参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `problemShape_` | `DistMatrixCoord const&` | [本轮行数, 每行列数, 卡数]（3 维，每维 uint32_t）。前两维是本轮单卡的有效范围。AllGather 搬运 A 时传 [本轮有效行数, K, RankSize]。 |
| `blockShapeInRank_` | `MatrixCoord const&` | [块高, 块宽]（2 维，每维 uint32_t）。指定每块的行数和列数，每块只涉及 1 张卡。 |
| `blockShape_` | `DistMatrixCoord const&` | [块高, 块宽, 覆盖卡数]（3 维，每维 uint32_t）。前两维是块的行数和列数，第 3 维是每块涉及的卡数。 |
| `coreSplit_` | `MatrixCoord const&` | [数据维核数, 卡维核数]（2 维，每维 uint32_t）。两维均须大于 0。例如 [4, 2] 表示沿数据块分配 4 个核、沿卡维分成 2 组，合计 8 个核。 |
| `loopsInRank_` | `MatrixCoord const&` | [行块数, 列块数]（2 维，每维 uint32_t）。按块计数。卡维的块数取自 problemShape_.rank()。 |

### 输出 调度对象。调用 GetBlockCoord 找到卡号和块，再查询偏移及尾块大小

### 约束说明

块高、块宽及分核的两个分量须为正。确定性调度仅支持方向 0。

### 调用示例

**AllGather MatMul** · AIV 在每轮 AllGather 前更新通信范围

矩阵 A 按行分批。最后一批可能不足整轮，调度器需要用本轮剩余行数重新计算任务范围。

```cpp
// 各轮复用 commBlockShape [块高, 块宽] 和 commCoreSplit [数据维核数, 卡维核数]。
CommScheduler commScheduler(commBlockShape, commCoreSplit);
for (uint32_t commIdx = 0; commIdx < commLoops; ++commIdx) {
    // 最后一轮只处理剩余行。A 的列数始终等于 K。
    auto rows = Min(commSizeM, params.problemShape.m() - commIdx * commSizeM);
    // shape 为 [本轮有效行数, K, RankSize]，blocks 仅保留 [行块数, 列块数]。
    Catccos::DistMatrixCoord shape{rows, params.problemShape.k(), params.rankSize};
    auto blocks = CeilDiv(MatrixCoord(shape.GetCoordInRank()), commBlockShape);
    commScheduler.UpdateProblem(shape, blocks);

    // AIV 按核号领取任务，循环步长为参与通信的核数。
    auto step = commScheduler.GetRealCore();
    auto tasks = commScheduler.GetCoreLoop();
    // 后续按本核编号和 step 遍历 tasks，确定每一块的目标卡。
}
```

**源码位置** [选择调度器 L68](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L68) · [更新本轮范围 L342](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L342)

**分块示例** 每卡 130 行、64 列，共 4 卡。问题形状为 [130, 64, 4]，通信块为 [128, 64]，每卡的行块数和列块数为 [2, 1]。普通调度共 8 项任务，尾块只搬 2 行。

**同样的 4 块数据，先发给哪张卡？**

每卡 2 行块 × 2 列块，按行展平为块 0 至 3。横轴是实际卡号，纵轴是卡内块号。取 4 卡、coreSplit = [2, 2]，关闭确定性填充。

![相同通信块在不同调度方向下的任务编号](../../../images/block_comm_swizzle.svg)

换一个数据块，起始卡号也跟着变。方向 0 的任务 0、1 分别落在块 0 的卡 0、块 1 的卡 1。方向 1 的任务 0、1 则把同一块 0 分给卡 0、2。

[GetBlockCoord L145](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L145) · [卡号偏移 L170](../../../../../include/catccos/catccos.hpp#L170)

**相关接口** [`DistMatrixCoord`](../../../../../include/catccos/dist_coord.hpp#L23)、[`BlockSchedulerCopyGatherA`](#blockschedulercopygathera)

## BlockCommSwizzle ParamsBase false

**源码** [`comm_block_swizzle.hpp` L47](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L47) · [L50](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L50) · 参数结构体 · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

从模板类型取得固定分核形状。

**继承关系** 嵌套模板 `ParamsBase` 的显式特化，无显式基类。

### 函数原型

```cpp
template <>
struct ParamsBase<false> {
    // 默认构造。
    ParamsBase();
};
```

### 参数说明

### 输入 无运行时参数，使用 CoreSplit_

### 输出 `IsDynamic_ = false` 时，`Params` 是 `ParamsBase<false>` 的别名。`CoreSplit()` 返回二维 `MatrixCoord`，两个分量分别为 `[数据维核数, 卡维核数]`，类型均为 `uint32_t`

### 约束说明

`IsDynamic_` 为 `false` 时使用，`CoreSplit_` 需提供静态方法 `ToCoord()`。

### 调用示例

```cpp
// 静态配置由调度器的类型别名确定。
using Scheduler = Catccos::Comm::Block::BlockCommSwizzle<false, CoreSplit>;
Scheduler::Params params{};
```

## BlockCommSwizzle ParamsBase false CoreSplit

**源码** [`comm_block_swizzle.hpp` L53](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L53) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

读取静态分核配置。

### 函数原型

```cpp
static MatrixCoord CoreSplit();
```

### 参数说明

### 输入 无显式参数。由 CoreSplit_ 模板类型提供

### 输出 返回 MatrixCoord [数据维核数, 卡维核数]（2 维，每维 uint32_t）。两个分量的乘积是参与通信的核数

### 约束说明

仅适用于静态分核，两个维度的核数均须为正。

### 调用示例

```cpp
// 读取编译时给出的数据维、卡维核数。
auto split = Scheduler::Params::CoreSplit();
```

**相关接口** [`ParamsBase<false>`](#blockcommswizzle-paramsbase-false)

## BlockCommSwizzle ParamsBase true

**源码** [`comm_block_swizzle.hpp` L56](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L56) · [L61](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L61) · [L64](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L64) · 参数结构体 · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

保存运行时指定的分核形状。

**继承关系** 嵌套模板 `ParamsBase` 的显式特化，无显式基类。

### 函数原型

```cpp
template <>
struct ParamsBase<true> {
    // 默认构造后先设置 coreSplit。
    ParamsBase();
    // 保存传入的形状。
    ParamsBase(MatrixCoord coreSplit_);
};
```

### 参数说明

### 输入 传入二维分核形状

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `coreSplit_` | `MatrixCoord` | [数据维核数, 卡维核数]（2 维，每维 uint32_t）。两维均须大于 0。例如 [4, 2] 表示沿数据块分配 4 个核、沿卡维分成 2 组，合计 8 个核。 |

### 输出 `IsDynamic_ = true` 时，`Params` 是 `ParamsBase<true>` 的别名。`CoreSplit()` 返回二维 `MatrixCoord`，两个分量分别为 `[数据维核数, 卡维核数]`，类型均为 `uint32_t`

### 约束说明

`IsDynamic_` 为 `true` 时使用。默认构造后须先写入有效的分核值。

### 调用示例

```cpp
// 将 8 个核分成 2 组，每组沿数据维分 4 份。
using Scheduler = Catccos::Comm::Block::BlockCommSwizzle<true, void>;
Scheduler::Params params{Catlass::MatrixCoord{4, 2}};
```

## BlockCommSwizzle ParamsBase true CoreSplit

**源码** [`comm_block_swizzle.hpp` L67](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L67) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

读取动态分核配置。

### 函数原型

```cpp
MatrixCoord CoreSplit() const;
```

### 参数说明

### 输入 无显式参数。读取当前对象保存的 coreSplit

### 输出 返回 MatrixCoord [数据维核数, 卡维核数]（2 维，每维 uint32_t）。两个分量的乘积是参与通信的核数

### 约束说明

构造时必须指定分核形状，或在读取前填入 `coreSplit`。

### 调用示例

```cpp
// 读取当前问题运行时指定的核数。
auto split = params.CoreSplit();
```

**相关接口** [`ParamsBase<true>`](#blockcommswizzle-paramsbase-true)

## `BlockCommSwizzle::UpdateProblem()`

**源码** [`comm_block_swizzle.hpp` L111](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L111) · [L118](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L118) · [L125](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L125) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

更新本轮形状并指定或推导各维的任务数。

### 函数原型

```cpp
void UpdateProblem(
    DistMatrixCoord const& problemShape_,
    DistMatrixCoord const& loops_);

void UpdateProblem(
    DistMatrixCoord const& problemShape_,
    MatrixCoord const& loopsInRank_);

void UpdateProblem(DistMatrixCoord const& problemShape_);
```

### 参数说明

### 输入 本轮矩阵形状及可选的二维或三维块数

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `problemShape_` | `DistMatrixCoord const&` | 输入 | [本轮行数, 每行列数, 卡数]（3 维，每维 uint32_t）。前两维是本轮单卡的有效范围。AllGather 搬运 A 时传 [本轮有效行数, K, RankSize]。 |
| `loops_` | `DistMatrixCoord const&` | 输入 | [行块数, 列块数, 卡维块数]（3 维，每维 uint32_t）。直接指定各维的块数，跳过按块大小向上取整的步骤。 |
| `loopsInRank_` | `MatrixCoord const&` | 输入 | [行块数, 列块数]（2 维，每维 uint32_t）。按块计数。卡维的块数取自 problemShape_.rank()。 |

### 输出 void。更新 problemShape 和 loops，保留分核方式与块大小。仅传形状时按各维向上取整计算块数

### 约束说明

须先初始化块形状和分核配置。手动传入块数时须与实际窗口一致。

### 调用示例

```cpp
// 末轮只剩 130 行，调度器根据块大小重新计算任务数。
commScheduler.UpdateProblem(Catccos::DistMatrixCoord{130, 64, 4});
```

**相关接口** [`GetCoreLoop()`](#blockcommswizzlegetcoreloop)

## `BlockCommSwizzle::GetCoreLoop()`

**源码** [`comm_block_swizzle.hpp` L132](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L132) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

获取本轮所有核合计的任务数。

### 函数原型

```cpp
uint32_t GetCoreLoop() const;
```

### 参数说明

### 输入 无显式参数，读取 loops 和分核配置

### 输出 uint32_t。通常为行块数 × 列块数 × 卡维块数。确定性调度先将每卡块数向上补齐至 coreSplit.row() 的整数倍

### 约束说明

先设置本轮形状。确定性调度的计数可能包含补齐项，访问前检查块是否有效。

### 调用示例

```cpp
// 查询本轮需要由全部通信核共同遍历的任务数。
auto tasks = commScheduler.GetCoreLoop();
```

**相关接口** [`GetRealCore()`](#blockcommswizzlegetrealcore)、[`GetBlockCoord()`](#blockcommswizzlegetblockcoord)

## `BlockCommSwizzle::GetRealCore()`

**源码** [`comm_block_swizzle.hpp` L142](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L142) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

计算当前分核配置使用的核数。

### 函数原型

```cpp
uint32_t GetRealCore() const;
```

### 参数说明

### 输入 无显式参数，读取 coreSplit

### 输出 uint32_t，等于 coreSplit.row() × coreSplit.column()

### 约束说明

分核形状的两维均须为正，乘积是各核遍历线性任务号的步长。

### 调用示例

```cpp
// 获取下一项任务相对当前任务的编号增量。
auto step = commScheduler.GetRealCore();
```

## `BlockCommSwizzle::GetBlockCoord()`

**源码** [`comm_block_swizzle.hpp` L145](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L145) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

从任务号得到块的行号、列号和目标卡号。

### 函数原型

```cpp
DistMatrixCoord GetBlockCoord(uint32_t taskIdx) const;
```

### 参数说明

### 输入 分配到本核的全局任务号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `taskIdx` | `uint32_t` | 输入 | 从 0 开始，小于 GetCoreLoop() 的任务编号。 |

### 输出 DistMatrixCoord [行块号, 列块号, 卡块号]（3 维，每维 uint32_t）。按块编号。每块覆盖 1 张卡时，第 3 维就是对端卡号。确定性调度产生的填充块可能越界，搬运前需检查

### 约束说明

`taskIdx` 小于 `GetCoreLoop()`。确定性调度仍可能产生超出实际网格的补齐块。

### 调用示例

```cpp
// 找到当前任务对应的行块、列块及目标卡。
auto coord = commScheduler.GetBlockCoord(taskIdx);
```

**相关接口** [`GetBlockOffset()`](#blockcommswizzlegetblockoffset)、[`GetBlockOffsetInRank()`](#blockcommswizzlegetblockoffsetinrank)

## `BlockCommSwizzle::GetBlockOffset()`

**源码** [`comm_block_swizzle.hpp` L152](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L152) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

将卡维合并到行维，计算拼接矩阵中的块起点。

### 函数原型

```cpp
MatrixCoord GetBlockOffset(DistMatrixCoord blockCoord) const;
```

### 参数说明

### 输入 包含卡号的三维块坐标

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockCoord` | `DistMatrixCoord` | 输入 | [行块号, 列块号, 卡块号]（3 维，每维 uint32_t）。由 GetBlockCoord 返回。每块覆盖 1 张卡时，第 3 维就是对端卡号。 |

### 输出 MatrixCoord [拼接行偏移, 列偏移]（2 维，每维 uint32_t）。行偏移为 (卡块号 × 每卡行块数 + 行块号) × 块高，列偏移为列块号 × 块宽。越界时返回 [UINT_MAX, UINT_MAX]，不能直接用作地址

### 约束说明

输入包含卡号。越界时返回 `[UINT_MAX, UINT_MAX]`，不可用作张量下标。

### 调用示例

```cpp
// 在按卡拼接的矩阵中定位目标块。
auto offset = commScheduler.GetBlockOffset(coord);
```

**相关接口** [`GetBlockOffsetInRank()`](#blockcommswizzlegetblockoffsetinrank)

## `BlockCommSwizzle::GetBlockOffsetInRank()`

**源码** [`comm_block_swizzle.hpp` L167](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L167) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

计算块在单卡矩阵中的起始行和列。

### 函数原型

```cpp
MatrixCoord GetBlockOffsetInRank(MatrixCoord blockCoordInRank) const;
```

### 参数说明

### 输入 不含卡号的二维块编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockCoordInRank` | `MatrixCoord` | 输入 | [行块号, 列块号]（2 维，每维 uint32_t）。卡内的行块和列块编号，均从 0 开始。 |

### 输出 MatrixCoord [卡内行偏移, 卡内列偏移]（2 维，每维 uint32_t）。行块号乘以块高，列块号乘以块宽，得到单卡矩阵中的起点。越界时返回 [UINT_MAX, UINT_MAX]，不能直接用作地址

### 约束说明

仅传入卡内二维块号，越界时返回 `[UINT_MAX, UINT_MAX]`。

### 调用示例

```cpp
// 去掉卡号维，定位本卡 A 分片中的数据起点。
auto local = commScheduler.GetBlockOffsetInRank({coord.row(), coord.column()});
```

**相关接口** [`GetActualBlockShapeByOffset()`](#blockcommswizzlegetactualblockshapebyoffset)

## `BlockCommSwizzle::GetActualBlockShapeByOffset()`

**源码** [`comm_block_swizzle.hpp` L176](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L176) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

按卡内元素偏移裁剪末尾不足整块的行和列。

### 函数原型

```cpp
MatrixCoord GetActualBlockShapeByOffset(MatrixCoord blockOffset);
```

### 参数说明

### 输入 以元素为单位的二维起点

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockOffset` | `MatrixCoord` | 输入 | [起始行, 起始列]（2 维，每维 uint32_t）。相对单卡矩阵左上角的行、列偏移，不计其他卡的行数。 |

### 输出 MatrixCoord [有效行数, 有效列数]（2 维，每维 uint32_t）。行、列分别取块大小和剩余长度的较小值。起点超出单卡范围的维度返回 0

### 约束说明

参数按元素计，须为卡内偏移，不能传拼接矩阵中的全局偏移。

### 调用示例

```cpp
// 末块从第 128 行开始，裁剪到本轮剩余范围。
auto extent = commScheduler.GetActualBlockShapeByOffset({128, 0});
```

**例子** 单卡形状为 [130, 64]，块大小为 [128, 64]。块编号 [1, 0] 对应起点 [128, 0]，余下 2 行，实际搬运范围为 [2, 64]。

## `BlockCommSwizzle::GetActualBlockShape()`

**源码** [`comm_block_swizzle.hpp` L184](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L184) · `Catccos::Comm::Block::BlockCommSwizzle`

### 功能说明

按卡内块编号裁剪末尾不足整块的行和列。

### 函数原型

```cpp
MatrixCoord GetActualBlockShape(MatrixCoord blockCoordInRank) const;
```

### 参数说明

### 输入 以块为单位的二维坐标

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockCoordInRank` | `MatrixCoord` | 输入 | [行块号, 列块号]（2 维，每维 uint32_t）。卡内的行块和列块编号，均从 0 开始。 |

### 输出 MatrixCoord [有效行数, 有效列数]（2 维，每维 uint32_t）。行、列分别取块大小和剩余长度的较小值。起点超出单卡范围的维度返回 0

### 约束说明

输入为卡内行列块编号。返回值任一维为 0 时无需搬运。

### 调用示例

```cpp
// 查询第 2 个行块的实际高度和宽度。
auto extent = commScheduler.GetActualBlockShape({1, 0});
```

**例子** 单卡形状为 [130, 64]，块大小为 [128, 64]。块编号 [1, 0] 对应起点 [128, 0]，余下 2 行，实际搬运范围为 [2, 64]。

## `BlockSchedulerCopyGatherA`

**源码** [`comm_block_swizzle.hpp` L193](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L193) · [L199](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L199) · [L202](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L202) · [L209](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L209) · 调度结构体 · `Catccos::Comm::Block`

### 功能说明

将聚集 A 的拷贝任务按卡、行块和列块编号。

**继承关系** 非模板结构体，无显式基类。

### 函数原型

```cpp
struct BlockSchedulerCopyGatherA {
    // 默认构造，使用前先设置网格。
    BlockSchedulerCopyGatherA() = default;
    // 完整指定各维块大小。
    BlockSchedulerCopyGatherA(
        DistMatrixCoord const& problemShape_,
        DistMatrixCoord const& tileShape_);
    // 由二维块大小补齐其余维度。
    BlockSchedulerCopyGatherA(
        DistMatrixCoord const& problemShape_,
        MatrixCoord const& tileShapeMN_);
};
```

### 参数说明

### 输入 全局形状及显式分块形状，或仅给出块的行列数

**构造参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `problemShape_` | `DistMatrixCoord const&` | [每卡行数, 每卡列数, 卡数]（3 维，每维 uint32_t）。前两维描述每张卡上要搬运的 A 分片，第 3 维是参与调度的卡数。 |
| `tileShape_` | `DistMatrixCoord const&` | [分块行数, 分块列数, 覆盖卡数]（3 维，每维 uint32_t）。指定一个搬运块在行、列和卡维上的大小，各维均须大于 0。 |
| `tileShapeMN_` | `MatrixCoord const&` | [分块行数, 分块列数]（2 维，每维 uint32_t）。每块覆盖 1 张卡，行、列大小均须大于 0。 |

### 输出 调度对象，将问题形状按块大小逐维向上取整，得到行、列和卡维的块数

### 约束说明

Tile 各维须为正。只传入二维 Tile 形状时，每个 Tile 对应一张卡。

### 调用示例

```cpp
// 4 卡，每卡 130 行 64 列，按 128 行一个 Tile 调度。
Catccos::Comm::Block::BlockSchedulerCopyGatherA gather(
    Catccos::DistMatrixCoord{130, 64, 4}, Catlass::MatrixCoord{128, 64});
```

**先列，再行，最后换卡**

取 2 张卡，每卡 2 行块、4 列块。列块号变化最快，一整行结束后再进入下一行。

![按列、行、卡号依次遍历](../../../images/copy_gather_a.svg)

每个块只覆盖一张卡。若每块为 [128, 64]，任务 5 就从卡 0 的第 128 行、第 64 列开始，行列编号均从 0 计。

[GetBlockCoord L217](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L217)

**相关接口** [`DistMatrixCoord`](../../../../../include/catccos/dist_coord.hpp#L23)

## `BlockSchedulerCopyGatherA::GetCoreLoops()`

**源码** [`comm_block_swizzle.hpp` L214](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L214) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### 功能说明

计算全部卡的分块任务总数。

### 函数原型

```cpp
uint32_t GetCoreLoops() const;
```

### 参数说明

### 输入 无显式参数，读取已计算的各维块数

### 输出 uint32_t。行、列和卡维的块数相乘得到任务总数

### 约束说明

先设置问题形状和 Tile 形状。结果包含卡维，各核按各自的步长遍历。

### 调用示例

```cpp
// 4 卡各有 2 个行块、1 个列块，合计 8 项。
auto tasks = gather.GetCoreLoops();
```

## `BlockSchedulerCopyGatherA::GetBlockCoord()`

**源码** [`comm_block_swizzle.hpp` L217](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L217) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### 功能说明

由线性任务号还原块编号与来源卡。

### 函数原型

```cpp
DistMatrixCoord GetBlockCoord(uint32_t loopIdx) const;
```

### 参数说明

### 输入 分配给当前核的任务号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | 输入 | 任务编号，从 0 开始，小于 GetCoreLoops()。 |

### 输出 DistMatrixCoord [行块号, 列块号, 卡块号]（3 维，每维 uint32_t）。列块号变化最快，其次为行块号，最后为卡块号

### 约束说明

`loopIdx` 须小于 `GetCoreLoops()`，且卡内行列网格非空。

### 调用示例

```cpp
// 每卡 2 块时，任务 2 对应卡 1 的首块。
auto coord = gather.GetBlockCoord(2);
```

## `BlockSchedulerCopyGatherA::GetBlockOffset()`

**源码** [`comm_block_swizzle.hpp` L226](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L226) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### 功能说明

由线性任务号直接计算数据块起点。

### 函数原型

```cpp
DistMatrixCoord GetBlockOffset(uint32_t loopIdx) const;
```

### 参数说明

### 输入 分配给当前核的任务号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `loopIdx` | `uint32_t` | 输入 | 任务编号，从 0 开始，小于 GetCoreLoops()。 |

### 输出 DistMatrixCoord [起始行, 起始列, 起始卡号]（3 维，每维 uint32_t）。将行块号、列块号、卡块号分别乘以对应的块大小，得到块的起点

### 约束说明

输入为线性任务号，范围为 `[0, GetCoreLoops())`。返回行、列和卡维起始偏移。

### 调用示例

```cpp
// 直接从任务编号取得对应的元素起点。
auto offset = gather.GetBlockOffset(loopIdx);
```

## `BlockSchedulerCopyGatherA::GetActualBlockShapeByOffset()`

**源码** [`comm_block_swizzle.hpp` L229](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L229) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### 功能说明

按起始偏移取得各维实际大小，处理尾块。

### 函数原型

```cpp
DistMatrixCoord GetActualBlockShapeByOffset(
    DistMatrixCoord const& blockOffset) const;
```

### 参数说明

### 输入 有效的数据块起点

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockOffset` | `DistMatrixCoord const&` | 输入 | [起始行, 起始列, 起始卡号]（3 维，每维 uint32_t）。前两维是卡内元素的位置，第 3 维是该块覆盖的第一张卡。 |

### 输出 DistMatrixCoord [有效行数, 有效列数, 覆盖卡数]（3 维，每维 uint32_t）。各维取分块大小和剩余长度的较小值。调用前需确认起点在有效范围内

### 约束说明

有效起点的每一维须位于问题范围内。超界后直接做无符号减法可能得到错误长度。

### 调用示例

```cpp
// 先求元素起点，再裁剪尾块。
auto offset = gather.GetBlockOffset(loopIdx);
auto extent = gather.GetActualBlockShapeByOffset(offset);
```

## `BlockSchedulerCopyGatherA::GetActualBlockShape()`

**源码** [`comm_block_swizzle.hpp` L235](../../../../../include/catccos/comm/block/comm_block_swizzle.hpp#L235) · `Catccos::Comm::Block::BlockSchedulerCopyGatherA`

### 功能说明

按块编号取得各维实际大小，处理尾块。

### 函数原型

```cpp
DistMatrixCoord GetActualBlockShape(DistMatrixCoord const& blockCoord) const;
```

### 参数说明

### 输入 有效的网格坐标

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `blockCoord` | `DistMatrixCoord const&` | 输入 | [行块号, 列块号, 卡块号]（3 维，每维 uint32_t）。各维均按块编号，从 0 开始。逐维乘以 tileShape 得到起点。 |

### 输出 DistMatrixCoord [有效行数, 有效列数, 覆盖卡数]（3 维，每维 uint32_t）。各维取分块大小和剩余长度的较小值。调用前需确认起点在有效范围内

### 约束说明

输入是三维块编号，须在当前网格内。返回的是形状，第三维表示覆盖的卡数。

### 调用示例

```cpp
// 最后一项拷贝任务只处理剩余的有效行列。
auto coord = gather.GetBlockCoord(gather.GetCoreLoops() - 1);
auto extent = gather.GetActualBlockShape(coord);
```

## 样例与源码

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../../../operators.md)。
