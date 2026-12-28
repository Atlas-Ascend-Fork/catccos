# CopyInt4GmToUbRowMajor / CopyInt4UbToGmRowMajor

[English](../../../../en/api/comm/tile/copy_int4_rowmajor.md)

> [代码位置](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

按行在 GM 和 UB 之间搬运打包的 INT4 数据。

适用算子　W4A4 矩阵乘、INT4 通信　·　模型类型　通用

以下为 `Catccos::Comm::Tile` 中的独立函数，不含模板参数。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`Int4GmVoidAddr`](#int4gmvoidaddr) | 取 INT4 张量对应的原始 GM 地址。 |
| [`Int4PackedRowBytes`](#int4packedrowbytes) | 根据逻辑列数计算一行打包后占用的字节数。 |
| [`Int4TightRowByteStride`](#int4tightrowbytestride) | 将紧密排列的 INT4 行步长换算成字节步长。 |
| [`CopyInt4GmToUbRowMajor`](#copyint4gmtoubrowmajor) | 将行主序 INT4 矩阵从 GM 搬到本核 UB。 |
| [`CopyInt4UbToGmRowMajor`](#copyint4ubtogmrowmajor) | 将打包后的 INT4 矩阵从 UB 写回 GM。 |

## 接口说明

### `Int4GmVoidAddr`

**源码** [`copy_int4_rowmajor.hpp` L24](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L24) · `Catccos::Comm::Tile`

### 功能说明

取 INT4 张量对应的原始 GM 地址。

### 函数原型

```cpp
__gm__ void* Int4GmVoidAddr(AscendC::GlobalTensor<AscendC::int4b_t> const& tensor);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tensor` | `AscendC::GlobalTensor<AscendC::int4b_t> const&` | 需要访问的 INT4 张量。 |

### 约束说明

传入有效的 INT4 GM 张量。该操作只取地址，不分配空间或转换元素。

### 调用示例

```cpp
// 为按字节传输的 INT4 数据取得 GM 起点。
auto ptr = Int4GmVoidAddr(gmInt4);
```

### `Int4PackedRowBytes`

**源码** [`copy_int4_rowmajor.hpp` L30](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L30) · `Catccos::Comm::Tile`

### 功能说明

根据逻辑列数计算一行打包后占用的字节数。

### 函数原型

```cpp
uint32_t Int4PackedRowBytes(uint32_t logicalCols);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `logicalCols` | `uint32_t` | 每行有效的逻辑 INT4 元素个数。 |

### 约束说明

按逻辑列数传参，每个 INT4 占 4 位。结果以字节为单位。

### 调用示例

```cpp
// 128 个 INT4 元素打包成 64 字节。
auto bytes = Int4PackedRowBytes(128);
```

### `Int4TightRowByteStride`

**源码** [`copy_int4_rowmajor.hpp` L38](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L38) · `Catccos::Comm::Tile`

### 功能说明

将紧密排列的 INT4 行步长换算成字节步长。

### 函数原型

```cpp
uint32_t Int4TightRowByteStride(uint32_t logicalRowStride);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `logicalRowStride` | `uint32_t` | 相邻两行起点之间的距离，以逻辑 INT4 元素计。 |

### 约束说明

传入布局中的逻辑行步长，含行尾填充。若已经换算成字节，不可重复换算。

### 调用示例

```cpp
// 为 DMA 计算 GM 中相邻两行的字节间隔。
auto pitch = Int4TightRowByteStride(layoutGm.stride(0));
```

### `CopyInt4GmToUbRowMajor`

**源码** [`copy_int4_rowmajor.hpp` L41](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L41) · `Catccos::Comm::Tile`

### 功能说明

将行主序 INT4 矩阵从 GM 搬到本核 UB。

### 函数原型

```cpp
void CopyInt4GmToUbRowMajor(
    AscendC::LocalTensor<AscendC::int4b_t> const& dstTensor, AscendC::GlobalTensor<AscendC::int4b_t> const& srcTensor,
    RowMajor const& layoutDst, RowMajor const& layoutSrc);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dstTensor` | `AscendC::LocalTensor<AscendC::int4b_t> const&` | 输出张量在当前块的起点。 |
| `srcTensor` | `AscendC::GlobalTensor<AscendC::int4b_t> const&` | 输入张量在当前块的起点。 |
| `layoutDst` | `RowMajor const&` | 目标行主序布局，行步长以逻辑 INT4 元素计。 |
| `layoutSrc` | `RowMajor const&` | 源行主序布局，行步长以逻辑 INT4 元素计。 |

### 约束说明

源和目标均按行主序描述。GM 行步长须覆盖有效列，UB 行距按 32 字节对齐。

### 调用示例

```cpp
// 先读入打包的 INT4 矩阵块，再交给后续流水。
CopyInt4GmToUbRowMajor(ubTile, gmTile, layoutUb, layoutGm);
```

### `CopyInt4UbToGmRowMajor`

**源码** [`copy_int4_rowmajor.hpp` L57](../../../../../include/catccos/comm/tile/copy_int4_rowmajor.hpp#L57) · `Catccos::Comm::Tile`

### 功能说明

将打包后的 INT4 矩阵从 UB 写回 GM。

### 函数原型

```cpp
void CopyInt4UbToGmRowMajor(
    AscendC::GlobalTensor<AscendC::int4b_t> const& dstTensor, AscendC::LocalTensor<AscendC::int4b_t> const& srcTensor,
    RowMajor const& layoutDst, RowMajor const& layoutSrc);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<AscendC::int4b_t> const&` | 输出张量在当前块的起点。 |
| `srcTensor` | `AscendC::LocalTensor<AscendC::int4b_t> const&` | 输入张量在当前块的起点。 |
| `layoutDst` | `RowMajor const&` | 目标行主序布局，行步长以逻辑 INT4 元素计。 |
| `layoutSrc` | `RowMajor const&` | 源行主序布局，行步长以逻辑 INT4 元素计。 |

### 约束说明

按目的布局确定有效行列。UB 行距须按 32 字节对齐，GM 行距不得小于有效行宽。

### 调用示例

```cpp
// 将 UB 中各行的有效字节写回紧密排列的 GM。
CopyInt4UbToGmRowMajor(gmTile, ubTile, layoutGm, layoutUb);
```

引用此文件　[跨卡 Tile 搬运](tile_remote_copy.md) · [AllGather MatMul W4A4](../../dgemm/kernel/allgather_matmul_w4a4.md)
