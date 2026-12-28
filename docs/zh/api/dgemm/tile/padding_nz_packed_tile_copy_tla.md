# PaddingNZPackedTileCopyTla

[English](../../../../en/api/dgemm/tile/padding_nz_packed_tile_copy_tla.md)

> [代码位置](../../../../../include/catccos/dgemm/tile/padding_nz_packed_tile_copy_tla.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 源码

[`PaddingNZPackedTileCopyTla`](../../../../../include/catccos/dgemm/tile/padding_nz_packed_tile_copy_tla.hpp#L21)

## 功能说明

MatMul AllReduce 算子的 Tile 层 NZ 布局填充与搬运实现，适用于 Atlas A2 / Atlas A3 平台。

适用算子　浅融合 MatMul AllReduce　·　模型类型　Dense

A 和 B 分别选择是否补齐。启用时按源布局选取 zN 或 nZ 作为读取标签，复用 CATLASS 的 L1 目标布局。通过 `CopyGmToL1A`、`CopyGmToL1B` 取得搬运类型。

## 函数原型

**继承关系** `Catccos::DGemm::Tile::PaddingNZPackedTileCopyTla` 公开继承 `Catlass::Gemm::Tile::PaddingPackedTileCopyTla`。沿用基类的 L1 张量与布局，按两个开关分别选择 A 和 B 的搬运类型。

```cpp
template <
    class ArchTag, class TensorA, class LayoutTagA, class TensorB, class LayoutTagB, class TensorC, class LayoutTagC,
    class TensorBias = void, class LayoutTagBias = void, bool IS_PADDING_A = false, bool IS_PADDING_B = false>
struct PaddingNZPackedTileCopyTla : Catlass::Gemm::Tile::PaddingPackedTileCopyTla<
    ArchTag, TensorA, LayoutTagA, TensorB, LayoutTagB, TensorC, LayoutTagC,
    TensorBias, LayoutTagBias, IS_PADDING_A, IS_PADDING_B> { /* 类型别名见下文 */ };
```

## 参数说明

### 模板参数

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `TensorA` | `class` | 左矩阵 A 的类型。 |
| `LayoutTagA` | `class` | 矩阵 A 的存储布局标签。 |
| `TensorB` | `class` | 右矩阵 B 的类型。 |
| `LayoutTagB` | `class` | 矩阵 B 的存储布局标签。 |
| `TensorC` | `class` | 矩阵乘结果 C 的类型。 |
| `LayoutTagC` | `class` | 输出矩阵 C 的存储布局标签。 |
| `TensorBias` | `class = void` | 偏置类型。支持空类型的特化用 void 关闭偏置。 |
| `LayoutTagBias` | `class = void` | 偏置矩阵的存储布局标签，禁用偏置时为 `void`。 |
| `IS_PADDING_A` | `bool = false` | 决定从 GM 加载对应输入时是否使用补齐的 NZ 布局。 |
| `IS_PADDING_B` | `bool = false` | 决定从 GM 加载对应输入时是否使用补齐的 NZ 布局。 |

## 约束说明

打开 `IS_PADDING_A` 或 `IS_PADDING_B` 时，相应 GM 输入须已按所选 NZ 布局补齐。开关只选择读取方式，不会改写 GM 中的数据。

## 调用示例

```cpp
// MatMul AllReduce 使用已选定的工作区布局，从 GM 向 L1 读入 A 和 B。
using TileCopy = Catccos::DGemm::Tile::PaddingNZPackedTileCopyTla<
    ArchTag, TensorWA, LayoutTagA, TensorWB, LayoutTagB, TensorC, LayoutTagC,
    void, void, PaddingAEnabled, PaddingBEnabled>;
using CopyA = typename TileCopy::CopyGmToL1A;
using CopyB = typename TileCopy::CopyGmToL1B;
```

- [`matmul_allreduce_shallow_fusion`](../../../../../examples/matmul_allreduce_shallow_fusion/README.md) · [`matmul_allreduce_shallow_fusion_device.h`](../../../../../examples/matmul_allreduce_shallow_fusion/matmul_allreduce_shallow_fusion_device.h)
