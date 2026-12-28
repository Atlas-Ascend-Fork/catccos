# DistMatrixCoord / DistGemmCoord

[English](../../en/api/dist_coord.md)

> [代码位置](../../../include/catccos/dist_coord.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](README.md)

## 概述

用行、列和卡号定位分布在多张卡上的矩阵块。

适用算子　分层 AllToAll、AllGather MatMul 等　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`DistMatrixCoord`](#distmatrixcoord) | 用行、列和卡维描述分布式矩阵，支持提取卡内坐标和检查越界。 |
| [`DistGemmCoord`](#distgemmcoord) | 用 M、N、K 和卡维描述矩阵乘任务，提取 A、B、C 各自使用的坐标。 |

### DistMatrixCoord · 5 个成员接口

| 接口名 | 描述 |
| --- | --- |
| [`row()`](#distmatrixcoordrow) | 读取或修改行分量。 |
| [`column()`](#distmatrixcoordcolumn) | 读取或修改列分量。 |
| [`rank()`](#distmatrixcoordrank) | 读取或修改卡维分量。 |
| [`GetCoordInRank()`](#distmatrixcoordgetcoordinrank) | 去掉卡维，取得单卡矩阵的行列坐标。 |
| [`IsOverflow()`](#distmatrixcoordisoverflow) | 判断行、列或卡号是否越界。 |

### DistGemmCoord · 8 个成员接口

| 接口名 | 描述 |
| --- | --- |
| [`m()`](#distgemmcoordm) | 读取或修改 M 维分量。 |
| [`n()`](#distgemmcoordn) | 读取或修改 N 维分量。 |
| [`k()`](#distgemmcoordk) | 读取或修改 K 维分量。 |
| [`rank()`](#distgemmcoordrank) | 读取或修改卡维分量。 |
| [`GetCoordMN()`](#distgemmcoordgetcoordmn) | 提取结果矩阵 C 的行、列坐标。 |
| [`GetCoordMK()`](#distgemmcoordgetcoordmk) | 提取左矩阵 A 的行、列坐标。 |
| [`GetCoordKN()`](#distgemmcoordgetcoordkn) | 提取右矩阵 B 的行、列坐标。 |
| [`GetCoordMNK()`](#distgemmcoordgetcoordmnk) | 去掉卡维，保留单卡矩阵乘的三个维度。 |

## `DistMatrixCoord`

**源码** [`dist_coord.hpp` L23](../../../include/catccos/dist_coord.hpp#L23) · [L31](../../../include/catccos/dist_coord.hpp#L31) · [L34](../../../include/catccos/dist_coord.hpp#L34) · [L37](../../../include/catccos/dist_coord.hpp#L37) · [L40](../../../include/catccos/dist_coord.hpp#L40) · `Catccos`

### 功能说明

用行、列和卡维描述分布式矩阵，支持提取卡内坐标和检查越界。

**继承关系** 非模板结构体，公开继承 `Catlass::Coord<3, uint32_t>`。三个分量依次表示行、列和卡维。

### 函数原型

```cpp
struct DistMatrixCoord : public Catlass::Coord<3, uint32_t> {
    using Index = uint32_t;
    using Base = Catlass::Coord<3, Index>;

    // 默认构造。使用前按需为三个分量赋值。
    DistMatrixCoord() = default;
    // 复制已有三维坐标 coord。
    DistMatrixCoord(Base const& coord);
    // 按行、列、卡维依次构造。
    DistMatrixCoord(Index row, Index column, Index rank);
    // 取 matrixCoord 的行列分量，再补上 rank。
    DistMatrixCoord(Catlass::Coord<2, Index> matrixCoord, Index rank);
    // 其余成员见下方说明。
};
```

### 参数说明

**类型别名** Index 为 uint32_t，Base 为 `Catlass::Coord<3, uint32_t>`。下表按构造方式选用对应参数。

**构造参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `row` | `Index` | 行坐标。描述形状时表示行数。 |
| `column` | `Index` | 列坐标。描述形状时表示列数。 |
| `rank` | `Index` | 定位元素或数据块时为从 0 开始的卡号，描述整体形状时为卡数 RankSize。 |
| `coord` | `Base const&` | [row, column, rank]（3 维，每维 uint32_t）。按行、列、卡的顺序复制。定位元素时是行号、列号和卡号，描述形状时是行数、列数和卡数。 |
| `matrixCoord` | `Catlass::Coord<2, Index>` | [row, column]（2 维，每维 uint32_t）。只含卡内的行和列，构造时再用 rank 补齐第 3 维。 |

### 输出 DistMatrixCoord [row, column, rank]（3 维，每维 uint32_t）。依次为行、列和卡维

### 约束说明

用于寻址时，三维下标均从 0 开始。默认构造后须先写入有效坐标。

### 调用示例

**AllGather MatMul** · AIV 确定发送目标和卡内块位置

调度器给出一组三维块编号。行、列决定从本卡 A 的哪里取数，卡号决定把这块数据发给谁。

```cpp
// 本卡为 0 号卡。[行块号, 列块号, 目标卡号] = [3, 5, 1]，编号从 0 开始。
Catccos::DistMatrixCoord commBlockCoord{3, 5, 1};
auto peer = commBlockCoord.rank();             // 目标卡号为 1。
auto block = commBlockCoord.GetCoordInRank();  // 取出卡内块编号 [3, 5]。

// 块大小为 [128, 64]，卡内起点为 [3 × 128, 5 × 64]，即 [384, 320]。
auto offset = commScheduler.GetBlockOffsetInRank(block);
```

**源码位置** [分块与选卡 L365](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L365)

## `DistMatrixCoord::row()`

**源码** [`dist_coord.hpp` L45](../../../include/catccos/dist_coord.hpp#L45) · [L48](../../../include/catccos/dist_coord.hpp#L48) · `Catccos::DistMatrixCoord`

### 功能说明

读取或修改行分量。

### 函数原型

```cpp
Index const& row() const;
Index& row();
```

### 参数说明

无显式参数，访问当前对象的行分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取行号。
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.row();
```

## `DistMatrixCoord::column()`

**源码** [`dist_coord.hpp` L51](../../../include/catccos/dist_coord.hpp#L51) · [L54](../../../include/catccos/dist_coord.hpp#L54) · `Catccos::DistMatrixCoord`

### 功能说明

读取或修改列分量。

### 函数原型

```cpp
Index const& column() const;
Index& column();
```

### 参数说明

无显式参数，访问当前对象的列分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取列号。
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.column();
```

## `DistMatrixCoord::rank()`

**源码** [`dist_coord.hpp` L57](../../../include/catccos/dist_coord.hpp#L57) · [L60](../../../include/catccos/dist_coord.hpp#L60) · `Catccos::DistMatrixCoord`

### 功能说明

读取或修改卡维分量。

### 函数原型

```cpp
Index const& rank() const;
Index& rank();
```

### 参数说明

无显式参数，访问当前对象的卡维分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取来源卡号。
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.rank();
```

## `DistMatrixCoord::GetCoordInRank()`

**源码** [`dist_coord.hpp` L63](../../../include/catccos/dist_coord.hpp#L63) · `Catccos::DistMatrixCoord`

### 功能说明

去掉卡维，取得单卡矩阵的行列坐标。

### 函数原型

```cpp
auto GetCoordInRank() const;
```

### 参数说明

无显式参数，读取当前坐标。

### 输出 返回 `Catlass::Coord<2, uint32_t>` [row, column]（2 维，每维 uint32_t）。保留原行、列分量，去掉卡维

### 约束说明

返回值不含卡维。跨卡寻址时需另行保留 `rank()`。

### 调用示例

```cpp
// 在矩阵分块时提取卡内行列坐标。
Catccos::DistMatrixCoord coord{3, 5, 1};
auto value = coord.GetCoordInRank();
```

## `DistMatrixCoord::IsOverflow()`

**源码** [`dist_coord.hpp` L66](../../../include/catccos/dist_coord.hpp#L66) · `Catccos::DistMatrixCoord`

### 功能说明

判断行、列或卡号是否越界。

### 函数原型

```cpp
bool IsOverflow(DistMatrixCoord const& bound) const;
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `bound` | `DistMatrixCoord const&` | 输入 | [行上界, 列上界, 卡维上界]（3 维，每维 uint32_t）。各维均不含上界。检查块编号时传入行块数、列块数和卡维块数。 |

### 输出 bool。任一维大于或等于对应上界时返回 true，其余情况返回 false

### 约束说明

`bound` 是各维的独占上界，必须与待检坐标使用相同单位。

### 调用示例

**MatMul ReduceScatter** · AIV 过滤调度时补齐的任务

确定性调度会把任务数补到核数的整数倍。计算搬运地址前，GetBlockOffset 先排除没有真实数据的块。

```cpp
// [行块数, 列块数, 卡数] = [2, 3, 4]。每维编号从 0 开始，均不能达到上界。
Catccos::DistMatrixCoord loops{2, 3, 4};
Catccos::DistMatrixCoord block{1, 2, 3};
bool valid = !block.IsOverflow(loops);  // true，[1, 2, 3] 是最后一个有效块。

// 每卡 6 个任务补齐到 8 个时，补出的第 2 号行块超出有效范围。
Catccos::DistMatrixCoord padding{2, 0, 3};
bool skip = padding.IsOverflow(loops);  // true，调度器返回无效位置。
```

**源码位置** [调度器检查 L167](../../../include/catccos/comm/block/comm_block_scheduler_reduce_scatter.hpp#L167) · [算子调用 L306](../../../include/catccos/dgemm/kernel/matmul_reduce_scatter.hpp#L306)

## `DistGemmCoord`

**源码** [`dist_coord.hpp` L72](../../../include/catccos/dist_coord.hpp#L72) · [L81](../../../include/catccos/dist_coord.hpp#L81) · [L84](../../../include/catccos/dist_coord.hpp#L84) · [L87](../../../include/catccos/dist_coord.hpp#L87) · `Catccos`

### 功能说明

用 M、N、K 和卡维描述矩阵乘任务，提取 A、B、C 各自使用的坐标。

**继承关系** 非模板结构体，公开继承 `Catlass::Coord<4, uint32_t>`。分量顺序为 `[M, N, K, rank]`。

### 函数原型

```cpp
struct DistGemmCoord : public Catlass::Coord<4, uint32_t> {
    using Index = uint32_t;
    using Base = Catlass::Coord<4, Index>;

    // 默认构造。使用前按需设置四个分量。
    DistGemmCoord() = default;
    // 复制已有四维坐标 coord。
    DistGemmCoord(Base const& coord);
    // 按 M、N、K 和卡维构造。
    DistGemmCoord(Index m, Index n, Index k, Index rank);
    // 其余成员见下方说明。
};
```

### 参数说明

**类型别名** Index 为 uint32_t，Base 为 `Catlass::Coord<4, uint32_t>`。下表按构造方式选用对应参数。

**构造参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `m` | `Index` | A 和输出 C 的行维。 |
| `n` | `Index` | B 和输出 C 的列维。 |
| `k` | `Index` | A 的列维、B 的行维，即矩阵乘的公共维度。 |
| `rank` | `Index` | 描述规模时表示来源数，定位任务时表示来源编号。若本卡已单独计算，编号需跳过本卡才能映射到实际卡号。 |
| `coord` | `Base const&` | [M, N, K, rank]（4 维，每维 uint32_t）。M 对应 A 和 C 的行，N 对应 B 和 C 的列，K 是 A、B 的公共维，rank 是卡维。 |

### 输出 DistGemmCoord [M, N, K, rank]（4 维，每维 uint32_t）。依次为输出行维、输出列维、公共维和卡维

### 约束说明

构造顺序为 `M, N, K, rank`。作为任务编号时，最后一维是卡号，作为形状时是参与卡数。

### 调用示例

**AllGather MatMul** · AIC 为一次矩阵乘定位 A、B、C

AIC 读取已聚集的远端 A 和本卡 B，结果写进对应来源卡的 C 分片。三个矩阵用到同一坐标的不同维度。

```cpp
// [M 偏移, N 偏移, K 偏移, 来源序号] = [128, 256, 0, 1]。来源序号跳过了本卡。
Catccos::DistGemmCoord blockOffset{128, 256, 0, 1};

// 找到实际来源卡后，在 A 的接收槽和 C 的输出分片中分别加上块内偏移。
auto offsetA = commOffsetA + blockOffset.GetCoordMK();  // A 加 [128, 0]。
auto offsetB = blockOffset.GetCoordKN();                // B 取 [0, 256]。
auto offsetC = commOffsetC + blockOffset.GetCoordMN();  // C 加 [128, 256]。
```

**源码位置** [计算块寻址 L279](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp#L279)

## `DistGemmCoord::m()`

**源码** [`dist_coord.hpp` L90](../../../include/catccos/dist_coord.hpp#L90) · [L102](../../../include/catccos/dist_coord.hpp#L102) · `Catccos::DistGemmCoord`

### 功能说明

读取或修改 M 维分量。

### 函数原型

```cpp
Index const& m() const;
Index& m();
```

### 参数说明

无显式参数，访问当前对象的 M 维分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取M 维。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.m();
```

## `DistGemmCoord::n()`

**源码** [`dist_coord.hpp` L93](../../../include/catccos/dist_coord.hpp#L93) · [L105](../../../include/catccos/dist_coord.hpp#L105) · `Catccos::DistGemmCoord`

### 功能说明

读取或修改 N 维分量。

### 函数原型

```cpp
Index const& n() const;
Index& n();
```

### 参数说明

无显式参数，访问当前对象的 N 维分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取N 维。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.n();
```

## `DistGemmCoord::k()`

**源码** [`dist_coord.hpp` L96](../../../include/catccos/dist_coord.hpp#L96) · [L108](../../../include/catccos/dist_coord.hpp#L108) · `Catccos::DistGemmCoord`

### 功能说明

读取或修改 K 维分量。

### 函数原型

```cpp
Index const& k() const;
Index& k();
```

### 参数说明

无显式参数，访问当前对象的 K 维分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取K 维。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.k();
```

## `DistGemmCoord::rank()`

**源码** [`dist_coord.hpp` L99](../../../include/catccos/dist_coord.hpp#L99) · [L111](../../../include/catccos/dist_coord.hpp#L111) · `Catccos::DistGemmCoord`

### 功能说明

读取或修改卡维分量。

### 函数原型

```cpp
Index const& rank() const;
Index& rank();
```

### 参数说明

无显式参数，访问当前对象的卡维分量。

### 输出 常量对象返回 Index const&，可写对象返回 Index&。Index 为 uint32_t，修改引用会更新原坐标

### 约束说明

可写对象返回可修改的引用。引用的生命周期受当前坐标对象限制。

### 调用示例

```cpp
// 在矩阵分块时提取来源卡号。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.rank();
```

## `DistGemmCoord::GetCoordMN()`

**源码** [`dist_coord.hpp` L114](../../../include/catccos/dist_coord.hpp#L114) · `Catccos::DistGemmCoord`

### 功能说明

提取结果矩阵 C 的行、列坐标。

### 函数原型

```cpp
auto GetCoordMN() const;
```

### 参数说明

无显式参数，读取当前坐标。

### 输出 返回 `Catlass::Coord<2, uint32_t>` [M, N]（2 维，每维 uint32_t）。对应输出 C 的行、列

### 约束说明

返回值不含卡维。跨卡寻址时需另行保留 `rank()`。

### 调用示例

```cpp
// 在矩阵分块时提取输出矩阵 C 的行列范围。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordMN();
```

## `DistGemmCoord::GetCoordMK()`

**源码** [`dist_coord.hpp` L117](../../../include/catccos/dist_coord.hpp#L117) · `Catccos::DistGemmCoord`

### 功能说明

提取左矩阵 A 的行、列坐标。

### 函数原型

```cpp
auto GetCoordMK() const;
```

### 参数说明

无显式参数，读取当前坐标。

### 输出 返回 `Catlass::Coord<2, uint32_t>` [M, K]（2 维，每维 uint32_t）。对应输入 A 的行、列

### 约束说明

返回值不含卡维。跨卡寻址时需另行保留 `rank()`。

### 调用示例

```cpp
// 在矩阵分块时提取左矩阵 A 的行列范围。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordMK();
```

## `DistGemmCoord::GetCoordKN()`

**源码** [`dist_coord.hpp` L120](../../../include/catccos/dist_coord.hpp#L120) · `Catccos::DistGemmCoord`

### 功能说明

提取右矩阵 B 的行、列坐标。

### 函数原型

```cpp
auto GetCoordKN() const;
```

### 参数说明

无显式参数，读取当前坐标。

### 输出 返回 `Catlass::Coord<2, uint32_t>` [K, N]（2 维，每维 uint32_t）。对应输入 B 的行、列

### 约束说明

返回值不含卡维。跨卡寻址时需另行保留 `rank()`。

### 调用示例

```cpp
// 在矩阵分块时提取右矩阵 B 的行列范围。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordKN();
```

## `DistGemmCoord::GetCoordMNK()`

**源码** [`dist_coord.hpp` L123](../../../include/catccos/dist_coord.hpp#L123) · `Catccos::DistGemmCoord`

### 功能说明

去掉卡维，保留单卡矩阵乘的三个维度。

### 函数原型

```cpp
auto GetCoordMNK() const;
```

### 参数说明

引用此文件　[通用坐标与填充](catccos.md) · [分层通信调度](comm/block/comm_block_hierarchical_swizzle.md) · [归约分散调度](comm/block/comm_block_scheduler_reduce_scatter.md) · [通信块分核](comm/block/comm_block_swizzle.md) · [专家输入计算调度](dgemm/block/block_scheduler_alltoallv_allgather.md)

### 输出 返回 `Catlass::Coord<3, uint32_t>` [M, N, K]（3 维，每维 uint32_t）。保留输出的行维、列维和矩阵乘的公共维，去掉卡维

### 约束说明

返回值不含卡维。跨卡寻址时需另行保留 `rank()`。

### 调用示例

```cpp
// 在矩阵分块时提取本卡矩阵乘的三个维度。
Catccos::DistGemmCoord coord{128, 256, 64, 1};
auto value = coord.GetCoordMNK();
```
