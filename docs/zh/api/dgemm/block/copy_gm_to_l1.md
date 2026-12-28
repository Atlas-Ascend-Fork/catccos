# CopyGmToL1

[English](../../../../en/api/dgemm/block/copy_gm_to_l1.md)

> [代码位置](../../../../../include/catccos/dgemm/block/copy_gm_to_l1.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

`Catlass::Gemm::Tile::CopyGmToL1` 的 `VectorLayout` 特化，用于将连续向量从 GM 读入 L1。

适用算子　矩阵乘输入搬运　·　模型类型　通用

**继承关系** 这是 `Catlass::Gemm::Tile::CopyGmToL1` 对 `GemmType<Element, layout::VectorLayout>` 的偏特化，无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CopyGmToL1::operator()`](#copygmtol1operator) | 从 GM 连续搬运一个向量到 L1，搬运字节数向上取整到 32 的倍数。 |

## 模板参数

### [`CopyGmToL1`](../../../../../include/catccos/dgemm/block/copy_gm_to_l1.hpp#L19)

```cpp
template <class ArchTag, class Element>
struct CopyGmToL1<ArchTag, Gemm::GemmType<Element, layout::VectorLayout>>;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `Element` | `class` | 源向量与目标向量共用的元素类型。 |

## 接口说明

### `CopyGmToL1::operator()`

**源码** [`copy_gm_to_l1.hpp` L32](../../../../../include/catccos/dgemm/block/copy_gm_to_l1.hpp#L32)

### 功能说明

从 GM 连续搬运一个向量到 L1，搬运字节数向上取整到 32 的倍数。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::LocalTensor<Element> const& dstTensor,
    AscendC::GlobalTensor<Element> const& srcTensor, LayoutDst const& layoutDst,
    LayoutSrc const& layoutSrc);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dstTensor` | `AscendC::LocalTensor<Element> const&` | L1 中的写入起点。 |
| `srcTensor` | `AscendC::GlobalTensor<Element> const&` | GM 中的读取起点。 |
| `layoutDst` | `LayoutDst const&` | 目标向量的 `VectorLayout`，当前特化未使用此参数。 |
| `layoutSrc` | `LayoutSrc const&` | 源向量的 `VectorLayout`，`shape(0)` 指定元素数。 |

### 约束说明

仅适用于向量布局。源、目标缓冲区都需容纳对齐后的数据。例如，搬运 5 个 `uint64_t` 元素时，实际读写 64 字节。

### 调用示例

```cpp
// 在乘加前把缩放向量从 GM 读入 L1。
copyGmToL1(dstTensor, srcTensor, layoutDst, layoutSrc);
```
