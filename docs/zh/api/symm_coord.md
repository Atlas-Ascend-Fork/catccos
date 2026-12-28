# SymmMatrixCoord

[English](../../en/api/symm_coord.md)

> [代码位置](../../../include/catccos/symm_coord.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](README.md)

## 概述

用行列坐标和本地、远端卡号描述同一通信块的两端位置。

适用算子　Dispatch、AllToAllV Grouped MatMul 等　·　模型类型　通用

`[row, column, local, remote]` 为四维坐标，每维均为 `uint32_t`。例如 `{8, 16, 0, 3}` 表示本卡 0 与卡 3 通信，矩阵起点是第 8 行、第 16 列。

**继承关系** `SymmMatrixCoord` 是非模板类，公开继承 `Catlass::Coord<4, uint32_t>`。四个分量按 `[行, 列, 本卡号, 对端卡号]` 排列。

结构声明见 [`SymmMatrixCoord`](../../../include/catccos/symm_coord.hpp#L24)，分量类型均为 `uint32_t`。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`SymmMatrixCoord`](#symmmatrixcoord) | 构造包含行号、列号、本卡号和对端卡号的四维坐标。 |
| [`row`](#row) | 返回矩阵行号的引用，非 `const` 对象可通过该引用修改值。 |
| [`column`](#column) | 返回矩阵列号的引用，非 `const` 对象可通过该引用修改值。 |
| [`local`](#local) | 返回本卡号的引用，非 `const` 对象可通过该引用修改值。 |
| [`remote`](#remote) | 返回对端卡号的引用，非 `const` 对象可通过该引用修改值。 |
| [`GetMatrixCoord`](#getmatrixcoord) | 提取二维矩阵坐标 [行号, 列号]。 |
| [`GetLocalCoord`](#getlocalcoord) | 提取三维坐标 [行号, 列号, 本卡号]。 |
| [`GetRemoteCoord`](#getremotecoord) | 提取三维坐标 [行号, 列号, 对端卡号]。 |

## 接口说明

### `SymmMatrixCoord`

**源码** [`symm_coord.hpp` L34](../../../include/catccos/symm_coord.hpp#L34) · [L37](../../../include/catccos/symm_coord.hpp#L37) · [L40](../../../include/catccos/symm_coord.hpp#L40) · [L45](../../../include/catccos/symm_coord.hpp#L45)

### 功能说明

构造包含行号、列号、本卡号和对端卡号的四维坐标。

### 函数原型

```cpp
CATLASS_HOST_DEVICE SymmMatrixCoord() = default;
CATLASS_HOST_DEVICE SymmMatrixCoord(Base const& coord);
CATLASS_HOST_DEVICE SymmMatrixCoord(Index row, Index column, Index local, Index remote);
CATLASS_HOST_DEVICE SymmMatrixCoord(MatrixCoord const& coord, Index local, Index remote);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coord` | `Base const&` | 复制四维坐标 `[row, column, local, remote]`。 |
| `row` | `Index` | 矩阵的行号，从 0 开始。 |
| `column` | `Index` | 矩阵的列号，从 0 开始。 |
| `local` | `Index` | 本卡在当前通信组内的编号，从 0 开始。 |
| `remote` | `Index` | 对端卡在当前通信组内的编号，从 0 开始。 |
| `coord` | `MatrixCoord const&` | 复制二维矩阵坐标 `[row, column]`，每维 `uint32_t`，另由 `local` 和 `remote` 指定两端卡号。 |

### 约束说明

位置按元素或分块编号表示时，行列须保持同一单位。本卡和对端编号均须小于通信组总卡数。

### 调用示例

```cpp
// 卡 0 与卡 1 搬运同一行列位置的数据块。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
```

### `row`

**源码** [`symm_coord.hpp` L50](../../../include/catccos/symm_coord.hpp#L50) · [L53](../../../include/catccos/symm_coord.hpp#L53)

### 功能说明

返回矩阵行号的引用，非 `const` 对象可通过该引用修改值。

### 函数原型

```cpp
CATLASS_HOST_DEVICE Index const& row() const;
CATLASS_HOST_DEVICE Index& row();
```

### 参数说明

无显式参数。

### 约束说明

非常量重载返回可写引用，修改后会直接更新原坐标。

### 调用示例

```cpp
// 定位通信块时取出行号。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.row();
```

### `column`

**源码** [`symm_coord.hpp` L56](../../../include/catccos/symm_coord.hpp#L56) · [L59](../../../include/catccos/symm_coord.hpp#L59)

### 功能说明

返回矩阵列号的引用，非 `const` 对象可通过该引用修改值。

### 函数原型

```cpp
CATLASS_HOST_DEVICE Index const& column() const;
CATLASS_HOST_DEVICE Index& column();
```

### 参数说明

无显式参数。

### 约束说明

非常量重载返回可写引用，修改后会直接更新原坐标。

### 调用示例

```cpp
// 定位通信块时取出列号。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.column();
```

### `local`

**源码** [`symm_coord.hpp` L62](../../../include/catccos/symm_coord.hpp#L62) · [L65](../../../include/catccos/symm_coord.hpp#L65)

### 功能说明

返回本卡号的引用，非 `const` 对象可通过该引用修改值。

### 函数原型

```cpp
CATLASS_HOST_DEVICE Index const& local() const;
CATLASS_HOST_DEVICE Index& local();
```

### 参数说明

无显式参数。

### 约束说明

非常量重载返回可写引用，修改后会直接更新原坐标。

### 调用示例

```cpp
// 定位通信块时取出本卡编号。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.local();
```

### `remote`

**源码** [`symm_coord.hpp` L68](../../../include/catccos/symm_coord.hpp#L68) · [L71](../../../include/catccos/symm_coord.hpp#L71)

### 功能说明

返回对端卡号的引用，非 `const` 对象可通过该引用修改值。

### 函数原型

```cpp
CATLASS_HOST_DEVICE Index const& remote() const;
CATLASS_HOST_DEVICE Index& remote();
```

### 参数说明

无显式参数。

### 约束说明

非常量重载返回可写引用，修改后会直接更新原坐标。

### 调用示例

```cpp
// 定位通信块时取出对端编号。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.remote();
```

### `GetMatrixCoord`

**源码** [`symm_coord.hpp` L74](../../../include/catccos/symm_coord.hpp#L74)

### 功能说明

提取二维矩阵坐标 [行号, 列号]。

### 函数原型

```cpp
CATLASS_HOST_DEVICE auto GetMatrixCoord() const;
```

### 参数说明

无显式参数。

### 约束说明

只提取坐标，不发起搬运。

### 调用示例

```cpp
// 定位通信块时取出不带卡号的行列坐标。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.GetMatrixCoord();
```

### `GetLocalCoord`

**源码** [`symm_coord.hpp` L77](../../../include/catccos/symm_coord.hpp#L77)

### 功能说明

提取三维坐标 [行号, 列号, 本卡号]。

### 函数原型

```cpp
CATLASS_HOST_DEVICE auto GetLocalCoord() const;
```

### 参数说明

无显式参数。

### 约束说明

只提取坐标，不发起搬运。

### 调用示例

```cpp
// 定位通信块时取出附带本卡编号的三维坐标。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.GetLocalCoord();
```

### `GetRemoteCoord`

**源码** [`symm_coord.hpp` L80](../../../include/catccos/symm_coord.hpp#L80)

### 功能说明

提取三维坐标 [行号, 列号, 对端卡号]。

### 函数原型

```cpp
CATLASS_HOST_DEVICE auto GetRemoteCoord() const;
```

### 参数说明

无显式参数。

### 约束说明

只提取坐标，不发起搬运。

### 调用示例

```cpp
// 定位通信块时取出附带对端编号的三维坐标。
Catccos::SymmMatrixCoord coord{3, 5, 0, 1};
auto value = coord.GetRemoteCoord();
```

引用此文件　[变长交换与聚集调度](comm/block/comm_block_scheduler_alltoallv_allgather.md) · [路由分发调度](comm/block/comm_block_scheduler_dispatch.md) · [归约分散调度](comm/block/comm_block_scheduler_reduce_scatter.md) · [归约后变长交换调度](comm/block/comm_block_scheduler_reducescatter_alltoallv.md) · [Grouped MatMul AllToAllV](dgemm/kernel/grouped_matmul_alltoallv.md)
