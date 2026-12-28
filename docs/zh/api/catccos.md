# 坐标与布局辅助函数

[English](../../en/api/catccos.md)

> [代码位置](../../../include/catccos/catccos.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](README.md)

## 概述

`Catccos` 提供坐标计算和任务映射接口。`Catccos::layout` 提供 `Capacity` 和 `AffineRankN`，`Catccos::Padding` 提供矩阵补齐接口。

适用算子　AllGather MatMul、QuantMatmul AllToAll 等　·　模型类型　通用

设二维网格有 4 行 4 列。`MatrixSwizzle<2, 0>` 先遍历同列的两行，再向右移动。下一组从右向左走。详见[矩阵分块走位图](../design/swizzle.md)。

**继承关系** `MatrixSwizzle`、`CommSwizzle`、`layout::AffineRankN` 和 `Padding::PaddingHelper` 均为独立的结构体模板，无显式基类。坐标运算函数直接接受 CATLASS 坐标。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`Numel`](#numel) | 将各维长度相乘，得到逻辑元素总数。 |
| [`Dot`](#dot) | 将各维坐标乘以对应步长后求和，加上起始偏移。 |
| [`Min`](#min) | 取两个标量或坐标各分量的较小值。 |
| [`Max`](#max) | 取两个标量或坐标各分量的较大值。 |
| [`ClipSub`](#clipsub) | 计算 `max(lhs - rhs, 0)`。对坐标按分量计算。 |
| [`MatrixSwizzle::GetCoord`](#matrixswizzlegetcoord) | 将线性任务号映射为当前块的多维坐标。 |
| [`CommSwizzle::GetCoord`](#commswizzlegetcoord) | 由任务号求行块、列块和访问的卡号。 |
| [`Capacity`](#capacity) | 按布局计算存储容量，计入行列间的空隙。 |
| [`AffineRankN`](#affinerankn) | 按各维步长构造 N 维仿射布局。 |
| [`AffineRankN::Packed`](#affineranknpacked) | 根据各维长度构造连续存储的布局。 |
| [`AffineRankN::operator()`](#affineranknoperator) | 按各维步长把坐标换算成线性偏移。 |
| [`GetWorkspaceLen`](#getworkspacelen) | 返回行数和列数分别向上取整到块大小后，工作区所需的元素数。 |
| [`IsNeedPadding`](#isneedpadding) | 根据行步长或列步长判断矩阵是否需要补齐。 |
| [`PaddingHelper::GetLayoutW`](#paddinghelpergetlayoutw) | `PADDING` 为 `true` 时返回补齐布局，为 `false` 时按原始行列数构造布局。 |
| [`SetTimerBuffer`](#settimerbuffer) | 设置设备端计时结果的写入地址。 |
| [`GetTimerBuffer`](#gettimerbuffer) | 取当前使用的计时缓冲区。 |

## 模板参数

### [`MatrixSwizzle`](../../../include/catccos/catccos.hpp#L124)

```cpp
template <uint32_t SWIZZLE_OFFSET = 1, uint32_t SWIZZLE_DIRECTION = 0>
struct MatrixSwizzle;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `SWIZZLE_OFFSET` | `uint32_t = 1` | 每组包含的行块数或列块数，须大于 0。 |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | `0` 按行分组，`1` 按列分组。 |

### [`CommSwizzle`](../../../include/catccos/catccos.hpp#L148)

```cpp
template <uint32_t SWIZZLE_DIRECTION = 0, bool IS_DETERMINISTIC = false>
struct CommSwizzle;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `SWIZZLE_DIRECTION` | `uint32_t = 0` | 将行列块展平为一维。`0` 按展平的块维分组，`1` 按卡维分组。 |
| `IS_DETERMINISTIC` | `bool = false` | 为 `true` 时，尾组沿用 `coreSplit[SWIZZLE_DIRECTION]` 指定的组大小。为 `false` 时，尾组按剩余数量缩小。 |

### [`AffineRankN`](../../../include/catccos/catccos.hpp#L194)

```cpp
template <int RANK_, typename Index_ = int32_t>
struct AffineRankN;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `RANK_` | `int` | 坐标维数。 |
| `Index_` | `typename = int32_t` | 单个坐标分量使用的整数类型。 |

### [`PaddingHelper`](../../../include/catccos/catccos.hpp#L257)

```cpp
template <class Type, bool PADDING>
struct PaddingHelper;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `Type` | `class` | 需要判断是否填充的矩阵类型，包含元素和布局。 |
| `PADDING` | `bool` | 控制是否选用补齐后的工作区布局。 |

## 接口说明

### `Numel`

**源码** [`catccos.hpp` L67](../../../include/catccos/catccos.hpp#L67)

### 功能说明

将各维长度相乘，得到逻辑元素总数。

### 函数原型

```cpp
template <typename Index, typename LongIndex, int RANK>
CATLASS_HOST_DEVICE LongIndex Numel(Catlass::Coord<RANK, Index, LongIndex> const& coord);
```

### 参数说明

`RANK` 是维数，`Index` 为各维长度类型，`LongIndex` 为乘积类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coord` | `Catlass::Coord<RANK, Index, LongIndex> const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`。对应各维的坐标，计算容量时各分量表示各维长度。 |

### 约束说明

各维是长度，乘积须能用 `LongIndex` 表示。

### 调用示例

```cpp
// 计算 128 行、64 列数据块的元素数。
auto elements = Catccos::Numel(Catlass::MakeCoord<uint32_t>(128, 64));  // 8192
```

### `Dot`

**源码** [`catccos.hpp` L78](../../../include/catccos/catccos.hpp#L78)

### 功能说明

将各维坐标乘以对应步长后求和，加上起始偏移。

### 函数原型

```cpp
template <typename Index, typename LongIndex, int RANK>
CATLASS_HOST_DEVICE LongIndex Dot(
    Catlass::Coord<RANK, Index> const& coord, Catlass::Coord<RANK, LongIndex> const& stride,
    LongIndex accumulator = {});
```

### 参数说明

`RANK` 是维数，`Index` 为坐标类型，`LongIndex` 为步长和累加结果类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coord` | `Catlass::Coord<RANK, Index> const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`。各维索引，与 stride 的维度顺序一致。 |
| `stride` | `Catlass::Coord<RANK, LongIndex> const&` | `[s₀, …, sᵣ₋₁]`，`r = RANK`，每维 `LongIndex`。各维相邻元素之间的线性偏移。 |
| `accumulator` | `LongIndex = {}` | 计算点积前的初始偏移。 |

### 约束说明

坐标与步长维数须相同，步长与累加初值单位一致。

### 调用示例

```cpp
// 按行步长 8 和列步长 1 计算元素偏移。
auto pos = Catlass::MakeCoord<uint32_t>(2, 3);
auto stride = Catlass::MakeCoord<int64_t>(8, 1);
auto offset = Catccos::Dot(pos, stride);  // 19
```

### `Min`

**源码** [`catccos.hpp` L87](../../../include/catccos/catccos.hpp#L87) · [L93](../../../include/catccos/catccos.hpp#L93)

### 功能说明

取两个标量或坐标各分量的较小值。

### 函数原型

```cpp
template <class T>
CATLASS_HOST_DEVICE constexpr auto Min(T const& lhs, T const& rhs);
template <typename Index, int RANK>
CATLASS_HOST_DEVICE constexpr auto Min(
    Catlass::Coord<RANK, Index> const& lhs, Catlass::Coord<RANK, Index> const& rhs);
```

### 参数说明

`T` 为比较对象类型。坐标重载中 `Index` 是分量类型，`RANK` 是维数。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `lhs` | `T const&` | 左操作数。 |
| `rhs` | `T const&` | 右操作数。 |
| `lhs` | `Catlass::Coord<RANK, Index> const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`。左操作数。 |
| `rhs` | `Catlass::Coord<RANK, Index> const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`。右操作数。 |

### 约束说明

两侧类型相同。坐标重载要求维数一致，并逐维比较。

### 调用示例

```cpp
// 最后一块只剩 37 行时裁剪到实际高度。
auto rows = Catccos::Min(128U, 37U);  // 37
```

### `Max`

**源码** [`catccos.hpp` L103](../../../include/catccos/catccos.hpp#L103) · [L109](../../../include/catccos/catccos.hpp#L109)

### 功能说明

取两个标量或坐标各分量的较大值。

### 函数原型

```cpp
template <class T>
CATLASS_HOST_DEVICE constexpr auto Max(T const& lhs, T const& rhs);
template <typename Index, int RANK>
CATLASS_HOST_DEVICE constexpr auto Max(
    Catlass::Coord<RANK, Index> const& lhs, Catlass::Coord<RANK, Index> const& rhs);
```

### 参数说明

`T` 为比较对象类型。坐标重载中 `Index` 是分量类型，`RANK` 是维数。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `lhs` | `T const&` | 左操作数。 |
| `rhs` | `T const&` | 右操作数。 |
| `lhs` | `Catlass::Coord<RANK, Index> const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`。左操作数。 |
| `rhs` | `Catlass::Coord<RANK, Index> const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`。右操作数。 |

### 约束说明

两侧类型相同。坐标重载逐维取较大的值。

### 调用示例

```cpp
// 给临时区保留至少一行。
auto rows = Catccos::Max(1U, validRows);
```

### `ClipSub`

**源码** [`catccos.hpp` L119](../../../include/catccos/catccos.hpp#L119)

### 功能说明

计算 `max(lhs - rhs, 0)`。对坐标按分量计算。

### 函数原型

```cpp
template <class T>
CATLASS_HOST_DEVICE constexpr auto ClipSub(T const& lhs, T const& rhs);
```

### 参数说明

`T` 为标量或支持逐分量处理的坐标类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `lhs` | `T const&` | 左操作数。 |
| `rhs` | `T const&` | 右操作数。 |

### 约束说明

两侧须为同一受支持类型，差为负时按零处理。

### 调用示例

```cpp
// 越过末行的核不再分配有效行。
auto remain = Catccos::ClipSub(96U, 128U);  // 0
```

### `MatrixSwizzle::GetCoord`

**源码** [`catccos.hpp` L126](../../../include/catccos/catccos.hpp#L126)

### 功能说明

将线性任务号映射为当前块的多维坐标。

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE static Catlass::MatrixCoord GetCoord(
    Catlass::MatrixCoord const& gridShape, uint32_t loopIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gridShape` | `Catlass::MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。分别为网格的行块数和列块数。 |
| `loopIdx` | `uint32_t` | 展开后的任务序号，从 0 开始。 |

### 约束说明

分组大小须为正，遍历方向取 0 或 1。`loopIdx` 须小于行列块数之积。

### 调用示例

```cpp
// 在 4 × 8 的任务网格中定位第 3 号矩阵块。
auto block = Catccos::MatrixSwizzle<2, 0>::GetCoord({4, 8}, 3);
```

### `CommSwizzle::GetCoord`

**源码** [`catccos.hpp` L150](../../../include/catccos/catccos.hpp#L150)

### 功能说明

由任务号求行块、列块和访问的卡号。

返回值为 `[row, column, rank]`，三维，每维 `uint32_t`。

### 函数原型

```cpp
CATLASS_DEVICE static DistMatrixCoord GetCoord(
    DistMatrixCoord const& gridShape, Catlass::MatrixCoord const& coreSplit, uint32_t loopIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gridShape` | `DistMatrixCoord const&` | `[row, column, rank]`，三维，每维 `uint32_t`。按块计的网格大小。分布式网格最后一维为卡数。 |
| `coreSplit` | `Catlass::MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。各方向参与处理的核数。 |
| `loopIdx` | `uint32_t` | 展开后的任务序号，从 0 开始。 |

### 约束说明

两个分核维度、卡数和每卡列块数须为正。方向取 0 或 1，任务号从 0 开始。

### 调用示例

```cpp
// 将双卡通信任务号还原为行块、列块和对端卡号。
auto part = Catccos::CommSwizzle<0>::GetCoord({4, 8, 2}, {2, 2}, 3);
```

### `Capacity`

**源码** [`catccos.hpp` L183](../../../include/catccos/catccos.hpp#L183)

### 功能说明

按元素数返回布局的存储容量。行主序取 `shape(0) × stride(0)`，列主序取 `shape(1) × stride(1)`。分布式布局见 [DistRowMajor](layout/dist_matrix.md)。

### 函数原型

```cpp
template <class Layout>
CATLASS_HOST_DEVICE constexpr int64_t Capacity(Layout const& layout);
```

### 参数说明

`Layout` 指定矩阵的存储布局。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `layout` | `Layout const&` | 当前张量或共享区的形状与步长。 |

### 约束说明

通用实现接受 `RowMajor` 和 `ColumnMajor`。返回元素数，包含存储步长中的填充。

### 调用示例

```cpp
// 为行主序输入查询包含行填充的元素总数。
auto elements = Catccos::layout::Capacity(Catlass::layout::RowMajor(4, 8));
```

### `AffineRankN`

**源码** [`catccos.hpp` L207](../../../include/catccos/catccos.hpp#L207)

### 功能说明

按各维步长构造 N 维仿射布局。

### 函数原型

```cpp
CATLASS_HOST_DEVICE AffineRankN(Stride const& stride = Stride());
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `stride` | `Stride const& = Stride()` | `[s₀, …, sᵣ₋₁]`，`r = RANK`，每维 `int64_t`。各维相邻元素之间的线性偏移。 |

### 约束说明

`RANK_` 须为正。显式构造时每一维都要提供对应步长。

### 调用示例

```cpp
// 建立每行 8 个元素、列连续的二维布局。
using Layout = Catccos::layout::AffineRankN<2>;
Layout layout(Catlass::MakeCoord<int64_t>(8, 1));
```

### `AffineRankN::Packed`

**源码** [`catccos.hpp` L210](../../../include/catccos/catccos.hpp#L210)

### 功能说明

根据各维长度构造连续存储的布局，最后一维的步长为 1。

### 函数原型

```cpp
CATLASS_HOST_DEVICE static AffineRankN Packed(TensorCoord const& extent);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `extent` | `TensorCoord const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`（默认 `int32_t`）。各坐标轴的长度。 |

### 约束说明

形状维数须等于 `RANK_`。末维连续，其他步长由后续各维长度相乘得到。

### 调用示例

```cpp
// 由 4 × 8 形状推导连续布局。
using Layout = Catccos::layout::AffineRankN<2>;
auto layout = Layout::Packed(Catlass::MakeCoord<int32_t>(4, 8));
```

### `AffineRankN::operator()`

**源码** [`catccos.hpp` L223](../../../include/catccos/catccos.hpp#L223)

### 功能说明

按各维步长把坐标换算成线性偏移。

### 函数原型

```cpp
CATLASS_HOST_DEVICE LongIndex operator()(TensorCoord const& coord) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coord` | `TensorCoord const&` | `[x₀, …, xᵣ₋₁]`，`r = RANK`，每维 `Index`（默认 `int32_t`）。各维的元素索引，顺序与构造时的步长一致。 |

### 约束说明

仅计算坐标与步长的点积，调用方须保证各维下标有效。

### 调用示例

```cpp
// 定位第 2 行第 3 列的元素。
using Layout = Catccos::layout::AffineRankN<2>;
auto layout = Layout::Packed(Catlass::MakeCoord<int32_t>(4, 8));
auto offset = layout(Catlass::MakeCoord<int32_t>(2, 3));  // 19
```

### `GetWorkspaceLen`

**源码** [`catccos.hpp` L231](../../../include/catccos/catccos.hpp#L231)

### 功能说明

返回行数和列数分别向上取整到块大小后，工作区所需的元素数。

### 函数原型

```cpp
template <class Layout>
size_t GetWorkspaceLen(Layout layout, size_t blockRows, size_t blockCols);
```

### 参数说明

`Layout` 须提供矩阵两个维度的长度。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `layout` | `Layout` | 当前张量或共享区的形状与步长。 |
| `blockRows` | `size_t` | 行数的对齐粒度，须大于 0。 |
| `blockCols` | `size_t` | 列数的对齐粒度，须大于 0。 |

### 约束说明

两个块长度须为正。返回值是元素数，换算字节数时需考虑元素位宽。

### 调用示例

```cpp
// 计算 129 × 63 矩阵按 128 × 64 分块补齐所需元素数。
auto elements = Catccos::Padding::GetWorkspaceLen(
    Catlass::layout::RowMajor(129, 63), 128, 64);  // 16384
```

### `IsNeedPadding`

**源码** [`catccos.hpp` L238](../../../include/catccos/catccos.hpp#L238) · [L248](../../../include/catccos/catccos.hpp#L248)

### 功能说明

行主序检查 `stride(0)`，列主序检查 `stride(1)`。步长大于等于 65536 或不能被 `align` 整除时返回 `true`，否则返回 `false`。

### 函数原型

```cpp
CATLASS_HOST_DEVICE bool IsNeedPadding(Catlass::layout::RowMajor layout, uint32_t align);
CATLASS_HOST_DEVICE bool IsNeedPadding(Catlass::layout::ColumnMajor layout, uint32_t align);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `layout` | `Catlass::layout::RowMajor` | 行主序布局，检查相邻两行起点的元素距离。 |
| `align` | `uint32_t` | 步长的对齐粒度，以元素为单位，须大于 0。 |
| `layout` | `Catlass::layout::ColumnMajor` | 列主序布局，检查相邻两列起点的元素距离。 |

### 约束说明

`align` 为正的元素数。连续行或列之间的步长达到 65536 时始终返回 `true`。

### 调用示例

```cpp
// 检查行主序矩阵的行步长是否满足 16 元素对齐。
bool pad = Catccos::Padding::IsNeedPadding(Catlass::layout::RowMajor(8, 17), 16);
```

### `PaddingHelper::GetLayoutW`

**源码** [`catccos.hpp` L274](../../../include/catccos/catccos.hpp#L274)

### 功能说明

`PADDING` 为 `true` 时返回补齐布局，为 `false` 时按原始行列数构造布局。

### 函数原型

```cpp
CATLASS_DEVICE static LayoutW GetLayoutW(uint32_t a, uint32_t b, uint32_t padA, uint32_t padB);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `a` | `uint32_t` | 原矩阵行数。 |
| `b` | `uint32_t` | 原矩阵列数。 |
| `padA` | `uint32_t` | 行维的补齐参数，仅在 `PADDING` 为 `true` 时传给补齐布局。 |
| `padB` | `uint32_t` | 列维的补齐参数，仅在 `PADDING` 为 `true` 时传给补齐布局。 |

### 约束说明

`Type` 须提供 `Layout` 和 `Element`。仅当 `PADDING` 为真时使用 `padA`、`padB`。

### 调用示例

```cpp
// 为待填充的输入 A 选择工作区布局。
auto layout = Catccos::Padding::PaddingHelper<AType, true>::GetLayoutW(m, k, padM, padK);
```

### `SetTimerBuffer`

**源码** [`catccos.hpp` L290](../../../include/catccos/catccos.hpp#L290)

### 功能说明

设置设备端计时结果的写入地址。

### 函数原型

```cpp
CATLASS_DEVICE void SetTimerBuffer(__gm__ uint8_t* timerBuffer);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `timerBuffer` | `__gm__ uint8_t*` | 设备端性能计时区地址。 |

### 约束说明

传入的设备地址须在使用期间有效。指针保存在当前 Block 内。

### 调用示例

```cpp
// 在 Kernel 入口设置本块打点用的缓冲区。
Catccos::SetTimerBuffer(ptrTimer);
```

### `GetTimerBuffer`

**源码** [`catccos.hpp` L292](../../../include/catccos/catccos.hpp#L292)

### 功能说明

取当前使用的计时缓冲区。

### 函数原型

```cpp
CATLASS_DEVICE __gm__ uint8_t* GetTimerBuffer();
```

### 参数说明

无显式参数。

### 约束说明

仅返回本 Block 保存的地址。未设置或未启用打点时，使用前先检查指针。

### 调用示例

```cpp
// 从本块取出已配置的打点区。
auto* timer = Catccos::GetTimerBuffer();
```

## 样例与源码

- [`allgather_matmul`](../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../operators.md)。
