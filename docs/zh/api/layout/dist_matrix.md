# DistRowMajor

[English](../../../en/api/layout/dist_matrix.md)

> [代码位置](../../../../include/catccos/layout/dist_matrix.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

通过行列步长和卡间步长计算元素偏移。

适用算子　使用分布式行主序矩阵的算子　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`DistRowMajor`](#distrowmajor) | 用三维形状和步长描述多卡矩阵的行主序布局。 |
| [`DistRowMajor::MakeAlignedLayout`](#distrowmajormakealignedlayout) | 按元素位宽补齐行步长，保留原始逻辑列数。 |
| [`DistRowMajor::GetOffset`](#distrowmajorgetoffset) | 把行、列和卡号换算为相对基址的元素偏移。 |
| [`DistRowMajor::GetTileLayout`](#distrowmajorgettilelayout) | 为子块保留原矩阵步长，返回三维或二维布局。 |
| [`DistRowMajor::shape`](#distrowmajorshape) | 读取或修改全部维度或指定维度的形状。 |
| [`DistRowMajor::stride`](#distrowmajorstride) | 读取或修改全部维度或指定维度的步长。 |
| [`Capacity<DistRowMajor>`](#capacity-distrowmajor) | 计算包含行尾和卡间填充的总存储容量。 |

## `DistRowMajor`

**源码** [`dist_matrix.hpp` L24](../../../../include/catccos/layout/dist_matrix.hpp#L24) · [L32](../../../../include/catccos/layout/dist_matrix.hpp#L32) · [L34](../../../../include/catccos/layout/dist_matrix.hpp#L34) · [L38](../../../../include/catccos/layout/dist_matrix.hpp#L38) · [L45](../../../../include/catccos/layout/dist_matrix.hpp#L45) · [L50](../../../../include/catccos/layout/dist_matrix.hpp#L50) · [L54](../../../../include/catccos/layout/dist_matrix.hpp#L54) · 布局类 · `Catccos::layout`

### 功能说明

用三维形状和步长描述多卡矩阵的行主序布局。

**继承关系** 非模板类，无显式基类。`MakeAlignedLayout<Element>` 单独接收元素类型。

### 函数原型

```cpp
class DistRowMajor {
public:
    static constexpr int32_t RANK = 3;
    using Index = uint32_t;
    using LongIndex = int64_t;
    using Shape = Catlass::Coord<RANK, Index>;
    using Stride = Catlass::Coord<RANK, LongIndex>;

    // 默认构造，形状和步长初值为零。
    constexpr DistRowMajor() = default;
    // 使用给定的三维形状和步长。
    constexpr DistRowMajor(Shape const& shape, Stride const& stride);
    // 分别设置三个维度的大小及步长。
    constexpr DistRowMajor(
        Index rows,
        Index cols,
        Index ranks,
        LongIndex strideRows,
        LongIndex strideCols,
        LongIndex strideRanks);
    // 按给定三维形状推导连续布局。
    constexpr DistRowMajor(Shape const& shape);
    // 由行数、列数和卡数推导连续布局。
    constexpr DistRowMajor(Index rows, Index cols, Index ranks);
    // 将二维矩阵形状与卡数组合。
    constexpr DistRowMajor(Catlass::MatrixCoord const& shape, Index ranks);
    // 其余成员见下方说明。
};
```

### 参数说明

**类型别名** Shape 为 `Catlass::Coord<3, uint32_t>`，记录各维的大小。Stride 为 `Catlass::Coord<3, int64_t>`，记录各维的元素步长。

**构造参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `shape` | `Shape const&` | [每卡行数, 每卡列数, 卡数]（3 维，每维 uint32_t）。每卡列数记录有效列数，不含行尾填充。 |
| `stride` | `Stride const&` | [行步长, 列步长, 卡间步长]（3 维，每维 int64_t）。沿行、列或卡维前进 1 个位置时，地址分别跨过的元素个数。 |
| `rows` | `Index` | 每卡矩阵的行数，Index 为 uint32_t。 |
| `cols` | `Index` | 每卡矩阵的逻辑列数。 |
| `ranks` | `Index` | 参与布局的卡数。 |
| `strideRows` | `LongIndex` | 相邻两行起点的元素距离，LongIndex 为 int64_t。 |
| `strideCols` | `LongIndex` | 同一行相邻两列的元素距离。 |
| `strideRanks` | `LongIndex` | 相邻两卡对应区域起点的元素距离。 |
| `shape` | `Catlass::MatrixCoord const&` | [每卡行数, 每卡列数]（2 维，每维 uint32_t）。此重载通过 ranks 单独传入卡数。 |

### 输出 DistRowMajor 布局对象。仅指定形状时，默认步长为 [cols, 1, rows × cols]，单位为元素

### 约束说明

显式指定步长时以元素计，底层存储须覆盖最后一张卡的有效区域。

### 调用示例

**MatMul ReduceScatter** · AIC 把分给其他卡的中间结果暂存到对称区

每个目标卡在当前缓冲槽中占一段连续空间。AIC 按目标卡号写入，后续通信阶段再从对应分片取数。

```cpp
// 形状 [行数, 列数, 卡数] = [4, 8, 2]，连续布局的步长为 [8, 1, 32]。
Catccos::layout::DistRowMajor layout{4, 8, 2};
Catccos::DistMatrixCoord pos{1, 2, 1};  // [行号, 列号, 卡号] = [1, 2, 1]。

// 先跳过卡 0 的 32 个元素，再移动 1 行、2 列。这里的单位是元素。
auto offset = layout.GetOffset(pos);  // 32 + 1 × 8 + 2 = 42
```

**源码位置** [构造布局 L199](../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L199) · [计算写入地址 L246](../../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L246)

**相关接口** [`DistRowMajor::MakeAlignedLayout`](#distrowmajormakealignedlayout)、[`DistRowMajor::GetOffset`](#distrowmajorgetoffset)、[`DistRowMajor::GetTileLayout`](#distrowmajorgettilelayout)、[`DistRowMajor::shape`](#distrowmajorshape)、[`DistRowMajor::stride`](#distrowmajorstride)、[`Capacity<DistRowMajor>`](#capacity-distrowmajor)

## `DistRowMajor::MakeAlignedLayout`

**源码** [`dist_matrix.hpp` L59](../../../../include/catccos/layout/dist_matrix.hpp#L59) · [L68](../../../../include/catccos/layout/dist_matrix.hpp#L68) · [L74](../../../../include/catccos/layout/dist_matrix.hpp#L74) · 静态函数 · `Catccos::layout`

### 功能说明

按元素位宽补齐行步长，保留原始逻辑列数。

### 函数原型

```cpp
template <class Element>
CATLASS_HOST_DEVICE constexpr static DistRowMajor MakeAlignedLayout(
    Shape const& shape);
template <class Element>
CATLASS_HOST_DEVICE constexpr static DistRowMajor MakeAlignedLayout(
    Index rows,
    Index cols,
    Index ranks);
template <class Element>
CATLASS_HOST_DEVICE constexpr static DistRowMajor MakeAlignedLayout(
    Catlass::MatrixCoord const& shape,
    Index ranks);
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `Element` | `class` | 矩阵的元素类型。根据其位宽计算每 512 字节可容纳的元素数。 |

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `shape` | `Shape const&` | 输入 | [每卡行数, 每卡列数, 卡数]（3 维，每维 uint32_t）。每卡列数记录有效列数，不含行尾填充。 |
| `rows` | `Index` | 输入 | 每卡行数。 |
| `cols` | `Index` | 输入 | 逻辑列数。 |
| `ranks` | `Index` | 输入 | 总卡数。 |
| `shape` | `Catlass::MatrixCoord const&` | 输入 | [每卡行数, 每卡列数]（2 维，每维 uint32_t）。此重载通过 ranks 单独传入卡数。 |

### 输出 DistRowMajor 布局对象。按 512 字节对齐每行的存储长度，逻辑列数保持不变。若补齐后每行占 `p` 个元素，则步长为 `[p, 1, 行数 × p]`

### 约束说明

以 16 位元素为例，行步长按 256 个元素对齐。形状 [4, 257, 2] 对应步长 [512, 1, 2048]，每张卡占 2048 个元素。

### 调用示例

```cpp
// 生成半精度通信区布局，保留逻辑列数 257。
auto layout = Catccos::layout::DistRowMajor::MakeAlignedLayout<half>(4, 257, 2);
```

**相关接口** [`DistRowMajor`](#distrowmajor-1)、[`Capacity<DistRowMajor>`](#capacity-distrowmajor)

## `DistRowMajor::GetOffset`

**源码** [`dist_matrix.hpp` L80](../../../../include/catccos/layout/dist_matrix.hpp#L80) · `Catccos::layout`

### 功能说明

把行、列和卡号换算为相对基址的元素偏移。

### 函数原型

```cpp
constexpr LongIndex GetOffset(DistMatrixCoord const& coord) const;
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `coord` | `DistMatrixCoord const&` | 输入 | [行号, 列号, 卡号]（3 维，每维 uint32_t）。前两维定位卡内元素，第 3 维选择分片。下标从 0 开始，调用前需检查边界。 |

### 输出 LongIndex（int64_t）。返回 row × stride(0) + column × stride(1) + rank × stride(2)，单位为元素

### 约束说明

各分量须在布局的有效范围内。返回值以元素计。

### 调用示例

```cpp
// 求第 1 张卡第 2 行第 3 列的偏移，交给通信块寻址。
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto offset = layout.GetOffset({2, 3, 1});  // 1 × 32 + 2 × 8 + 3 = 51
```

**相关接口** [`DistRowMajor`](#distrowmajor)、[`DistMatrixCoord`](../../../../include/catccos/dist_coord.hpp#L23)

## `DistRowMajor::GetTileLayout`

**源码** [`dist_matrix.hpp` L85](../../../../include/catccos/layout/dist_matrix.hpp#L85) · [L91](../../../../include/catccos/layout/dist_matrix.hpp#L91) · `Catccos::layout`

### 功能说明

为子块保留原矩阵步长，返回三维或二维布局。

### 函数原型

```cpp
constexpr DistRowMajor GetTileLayout(DistMatrixCoord const& shape) const;
Catlass::layout::RowMajor GetTileLayout(Catlass::MatrixCoord const& shape) const;
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `shape` | `DistMatrixCoord const&` | 输入 | [子块行数, 子块列数, 覆盖卡数]（3 维，每维 uint32_t）。保留原布局沿行、列和卡维的步长。 |
| `shape` | `Catlass::MatrixCoord const&` | 输入 | [子块行数, 子块列数]（2 维，每维 uint32_t）。截取单卡子块，保留原布局的行、列步长。 |

### 输出 传三维坐标时返回 DistRowMajor 并保留全部步长。传二维形状时返回 Catlass::layout::RowMajor 并保留行列步长

### 约束说明

只改变视图的有效范围，不移动数据。子块的首地址偏移需另行计算。

### 调用示例

```cpp
// 创建仅覆盖有效尾块的二维视图，保留父布局行步长。
Catccos::layout::DistRowMajor layout(128, 256, 2);
auto tile = layout.GetTileLayout(Catlass::MatrixCoord{32, 64});
```

**相关接口** [`DistRowMajor::GetOffset`](#distrowmajorgetoffset)

## `DistRowMajor::shape`

**源码** [`dist_matrix.hpp` L97](../../../../include/catccos/layout/dist_matrix.hpp#L97) · [L100](../../../../include/catccos/layout/dist_matrix.hpp#L100) · [L103](../../../../include/catccos/layout/dist_matrix.hpp#L103) · [L106](../../../../include/catccos/layout/dist_matrix.hpp#L106) · `Catccos::layout`

### 功能说明

读取或修改全部维度或指定维度的形状。

### 函数原型

```cpp
Shape shape() const;
Shape& shape();
typename Shape::Index shape(int idx) const;
typename Shape::Index& shape(int idx);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `idx` | `int` | 输入 | 维度下标 0、1、2，依次对应行数、列数、卡数。 |

### 输出 不传 idx 时返回 Shape [每卡行数, 每卡列数, 卡数]（3 维，每维 uint32_t）。传入 idx 时返回对应的 uint32_t 分量。常量对象返回副本，可写对象返回引用

### 约束说明

修改 shape 不会重新推导其他字段，需同时保证形状、步长和实际内存容量相符。

### 调用示例

```cpp
// 查询跨卡布局中的逻辑列数。
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto columns = layout.shape(1);  // 8
```

## `DistRowMajor::stride`

**源码** [`dist_matrix.hpp` L109](../../../../include/catccos/layout/dist_matrix.hpp#L109) · [L112](../../../../include/catccos/layout/dist_matrix.hpp#L112) · [L115](../../../../include/catccos/layout/dist_matrix.hpp#L115) · [L118](../../../../include/catccos/layout/dist_matrix.hpp#L118) · `Catccos::layout`

### 功能说明

读取或修改全部维度或指定维度的步长。

### 函数原型

```cpp
Stride stride() const;
Stride& stride();
typename Stride::Index stride(int idx) const;
typename Stride::Index& stride(int idx);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `idx` | `int` | 输入 | 维度下标 0、1、2，依次对应行、列和卡之间的元素距离。 |

### 输出 不传 idx 时返回 Stride [行步长, 列步长, 卡间步长]（3 维，每维 int64_t）。每维的单位都是元素。传入 idx 时返回对应的 int64_t 分量。常量对象返回副本，可写对象返回引用

### 约束说明

修改 stride 不会重新推导其他字段，需同时保证形状、步长和实际内存容量相符。

### 调用示例

```cpp
// 获取相邻两张卡的数据起点相隔多少个元素。
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto peerStride = layout.stride(2);  // 32
```

## Capacity DistRowMajor

**源码** [`dist_matrix.hpp` L126](../../../../include/catccos/layout/dist_matrix.hpp#L126) · 函数特化 · `Catccos::layout`

### 功能说明

计算包含行尾和卡间填充的总存储容量。

`Catccos::layout::Capacity<Layout>` 的函数模板显式特化，按卡维步长计算容量。

### 函数原型

```cpp
template <>
CATLASS_HOST_DEVICE constexpr int64_t Capacity<DistRowMajor>(
    DistRowMajor const& layout);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `layout` | `DistRowMajor const&` | 输入 | 参与计算的布局，卡间步长应包含一张卡对应区域的全部存储。 |

引用此文件　[AllToAllV Grouped MatMul](../dgemm/kernel/alltoallv_grouped_matmul.md) · [AllToAllV Grouped MatMul](../dgemm/kernel/ascend950_alltoallv_grouped_matmul.md) · [MatMul AllToAll](../dgemm/kernel/ascend950_matmul_alltoall.md) · [MXFP8 MatMul AllToAll（沿 M 切分）](../dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.md) · [MXFP8 MatMul AllToAll（沿 N 切分）](../dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md)

### 输出 int64_t。结果等于 layout.shape(2) × layout.stride(2)，单位为元素

### 约束说明

结果是元素数，包含卡间步长中的填充。分配内存时再按元素位宽换算为字节。

### 调用示例

```cpp
// 为两张卡查询连续行主序布局所需的容量。
Catccos::layout::DistRowMajor layout(4, 8, 2);
auto elements = Catccos::layout::Capacity(layout);  // 64
```

**相关接口** [`DistRowMajor::MakeAlignedLayout`](#distrowmajormakealignedlayout)
