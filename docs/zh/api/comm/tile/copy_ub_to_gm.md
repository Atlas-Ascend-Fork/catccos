# CopyUb2Gm

[English](../../../../en/api/comm/tile/copy_ub_to_gm.md)

> [代码位置](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 源码

[`copy_ub_to_gm.hpp` L41](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp#L41) · `Catccos::Comm::Tile`

## 功能说明

[Atlas A2 特化](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp#L28) 从行主序 UB 数据的每行读取一个元素，在 GM 中连续写成向量。源和目标元素类型须一致。

适用算子　远端数据拆分、分块拷贝　·　模型类型　通用

**继承关系** `CopyUb2Gm` 通过架构、源类型和目标类型选择偏特化。此处的 `Element` 为输入和输出共用的元素类型。无显式基类。

## 函数原型

```cpp
template <class ArchTag, class GmSrcType, class GMDstType>
struct CopyUb2Gm;

template <typename Element>
struct CopyUb2Gm<
    Arch::AtlasA2, Gemm::GemmType<Element, Catlass::layout::RowMajor>,
    Gemm::GemmType<Element, Catlass::layout::VectorLayout>> {
    void operator()(
        AscendC::GlobalTensor<Element> const& dstTensor, AscendC::LocalTensor<Element> const& srcTensor,
        LayoutDst const& layoutDst, LayoutSrc const& layoutSrc);
};
```

## 参数说明

### 模板参数

### [`CopyUb2Gm`](../../../../../include/catccos/comm/tile/copy_ub_to_gm.hpp#L22)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag` | `class` | 该特化使用 `Arch::AtlasA2`。 |
| `GmSrcType` | `class` | UB 中的源类型，布局为 `RowMajor`。 |
| `GMDstType` | `class` | GM 中的目标类型，布局为 `VectorLayout`。 |
| `Element` | `typename` | 在该偏特化中由源和目标类型共同确定的元素类型。 |

### 搬运参数

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<Element> const&` | 输出张量在当前块的起点。 |
| `srcTensor` | `AscendC::LocalTensor<Element> const&` | 输入张量在当前块的起点。 |
| `layoutDst` | `LayoutDst const&` | 目标向量布局，`shape(0)` 给出要写入的元素数。 |
| `layoutSrc` | `LayoutSrc const&` | 源矩阵布局，按行步长和有效列数计算搬运间隔。 |

## 约束说明

仅适用于 `AtlasA2` 的行主序到向量布局特化。两端元素类型相同，源中每一行提供一个待写回元素。

## 调用示例

```cpp
// 从每行取一个逐 Token 缩放因子，写到 GM 中的连续向量。
copyUbToGm(gmScales, ubScales, layoutVector, layoutRows);
```

引用此文件　[双输出 Tile 拷贝策略](tile_remote_chunk_copy.md)
