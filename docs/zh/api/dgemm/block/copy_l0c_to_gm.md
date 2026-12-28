# CatccosCopyL0CToGm

[English](../../../../en/api/dgemm/block/copy_l0c_to_gm.md)

> [代码位置](../../../../../include/catccos/dgemm/block/copy_l0c_to_gm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

`Catlass::Gemm::Tile::CatccosCopyL0CToGm` 通过 Fixpipe 将 L0C 中的累加结果写回 GM。

适用算子　矩阵乘结果写回　·　模型类型　通用

**继承关系** `CatccosCopyL0CToGm` 的主模板拒绝未支持的组合。下述偏特化面向 `AtlasA2`、行主序输出和按通道量化，无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CatccosCopyL0CToGm::operator()`](#catccoscopyl0ctogmoperator) | 按通道反量化并将结果写回 GM，可选用 ReLU 激活。 |

## 模板参数

### [`CatccosCopyL0CToGm`](../../../../../include/catccos/dgemm/block/copy_l0c_to_gm.hpp#L19)

```cpp
template <
    class ArchTag, class ElementAccumulator, class GmType,
    ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT, bool ReluEnable = false>
struct CatccosCopyL0CToGm;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag` | `class` | 本文件提供 `Catlass::Arch::AtlasA2` 特化。 |
| `ElementAccumulator` | `class` | 累加结果的元素类型。 |
| `GmType` | `class` | 目标类型为 `Gemm::GemmType<ElementDst, layout::RowMajor>`。 |
| `DEQUANT_GRANULARITY` | `ScaleGranularity = ScaleGranularity::NO_QUANT` | 需显式指定 `ScaleGranularity::PER_CHANNEL`。默认值无法匹配本文件的特化。 |
| `ReluEnable` | `bool = false` | 写回时是否执行 ReLU。 |

## 接口说明

### `CatccosCopyL0CToGm::operator()`

**源码** [`copy_l0c_to_gm.hpp` L41](../../../../../include/catccos/dgemm/block/copy_l0c_to_gm.hpp#L41)

### 功能说明

按通道反量化并将结果写回 GM，可选用 ReLU 激活。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementDst> const& dst, AscendC::LocalTensor<ElementSrc> const& src,
    AscendC::LocalTensor<uint64_t> cbufWorkspace, LayoutDst const& dstLayout,
    LayoutSrc const& srcLayout, uint8_t unitFlag = 0);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dst` | `AscendC::GlobalTensor<ElementDst> const&` | GM 中结果矩阵的写入起点。 |
| `src` | `AscendC::LocalTensor<ElementSrc> const&` | L0C 中待写回的累加结果。 |
| `cbufWorkspace` | `AscendC::LocalTensor<uint64_t>` | L1 中的逐通道反量化缩放因子，供 Fixpipe 写回时使用。 |
| `dstLayout` | `LayoutDst const&` | GM 中的行主序布局，提供写回的行数、列数和行步长。 |
| `srcLayout` | `LayoutSrc const&` | L0C 中的 `zN` 布局，Fixpipe 源步长取 `stride(3) / stride(0)`。 |
| `unitFlag` | `uint8_t = 0` | 控制矩阵乘累加与写回的硬件同步标记。 |

### 约束说明

源采用 zN 布局，目标采用行主序。按通道量化时 `cbufWorkspace` 须包含当前列块的缩放数据。

### 调用示例

```cpp
// 用 Fixpipe 完成按通道反量化并将当前块写回 GM。
copyL0CToGm(dst, src, cbufWorkspace, dstLayout, srcLayout, unitFlag);
```
