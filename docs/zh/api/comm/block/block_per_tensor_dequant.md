# BlockEpilogue （按列反量化）

[English](../../../../en/api/comm/block/block_per_tensor_dequant.md)

> [代码位置](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

沿 N 维读取缩放向量，将同一列的缩放因子广播到各行，计算 `D[i, j] = C[i, j] × scale[j]`。

行主序矩阵 C 使用 INT32，行主序矩阵 D 使用 FP16 或 BF16。缩放向量可与 D 使用相同的元素类型，或使用 [FP32 特化](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L263)。

适用算子　带反量化的矩阵乘　·　模型类型　通用

**继承关系** `Catlass::Epilogue::Block::BlockEpilogue` 的两个偏特化都选用 `AtlasA2PerTensorDequant`。当缩放向量类型为 `GemmType<float, LayoutScale_>` 时匹配 [FP32 缩放特化](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L263)。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockEpilogue`](#blockepilogue) | 关联缩放向量和输出矩阵，并在 UB 中划分反量化所需的缓冲区。 |
| [`UpdateParams`](#updateparams) | 切换到下一块数据的运行参数，复用已分配的核内资源。 |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | 将累加矩阵 C 按列反量化，结果写入 D。 |

## 模板参数

```cpp
template <
    uint32_t UB_STAGES_, class CType_, class ScaleType_, class DType_, class TileRowBroadcastMul_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    AtlasA2PerTensorDequant<UB_STAGES_>, CType_, ScaleType_, DType_, TileRowBroadcastMul_, TileCopy_,
    EpilogueTileSwizzle_>;

template <
    uint32_t UB_STAGES_, class CType_, class LayoutScale_, class DType_, class TileRowBroadcastMul_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    AtlasA2PerTensorDequant<UB_STAGES_>, CType_, GemmType<float, LayoutScale_>, DType_, TileRowBroadcastMul_, TileCopy_,
    EpilogueTileSwizzle_>;
```

### [`BlockEpilogue`](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L38)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `CType_` | `class` | 矩阵乘结果 C 的类型。 |
| `ScaleType_` | `class` | 列缩放向量的类型，布局为 `VectorLayout`。 |
| `LayoutScale_` | `class` | FP32 缩放特化使用的列向量布局，取 `Catlass::layout::VectorLayout`。 |
| `DType_` | `class` | 后处理输出 D 的元素及布局类型。 |
| `TileRowBroadcastMul_` | `class` | 将列缩放向量广播到各行并执行逐元素乘法。 |
| `TileCopy_` | `class` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `EpilogueTileSwizzle_` | `class` | 后处理在一个块内遍历 Tile 的顺序。 |

## 运行参数

### [`Params`](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L86)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ptrScale` | `__gm__ ElementScale* = nullptr` | GM 中长度为 N 的列缩放向量的起始地址。 |
| `layoutScale` | `LayoutScale` | 缩放向量的布局，用列偏移定位当前块。 |
| `ptrD` | `__gm__ ElementD* = nullptr` | 后处理结果 D 的写入位置。 |
| `layoutD` | `LayoutD` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |

## 接口说明

### `BlockEpilogue`

**源码** [`block_per_tensor_dequant.hpp` L104](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L104) · [FP32 缩放 L327](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L327) · `Catlass::Epilogue::Block`

### 功能说明

关联缩放向量和输出矩阵，并在 UB 中划分反量化所需的缓冲区。

### 函数原型

```cpp
BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params = Params{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | 当前核可用的 UB、L1 和流水资源。 |
| `params` | `Params const& = Params{}` | 当前特化的配置，字段见本页的运行参数。 |

### 约束说明

`C` 用行主序 INT32，`D` 用行主序 FP16 或 BF16。列向量 `scale` 与 `D` 同类型或为 FP32。

### 调用示例

```cpp
// 用当前核的 UB 资源和本次输出地址创建反量化对象。
BlockEpilogue epilogue(resource, params);
```

### `UpdateParams`

**源码** [`block_per_tensor_dequant.hpp` L151](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L151) · [FP32 缩放 L373](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L373) · `Catlass::Epilogue::Block`

### 功能说明

切换到下一块数据的运行参数，复用已分配的核内资源。

### 函数原型

```cpp
void UpdateParams(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 当前特化的配置，字段见本页的运行参数。 |

### 约束说明

只更新参数对象。新缩放向量的长度须覆盖当前块涉及的列，输出布局须与新地址匹配。

### 调用示例

```cpp
// 切到下一组专家的缩放向量和输出区。
epilogue.UpdateParams(nextParams);
```

### `BlockEpilogue::operator()`

**源码** [`block_per_tensor_dequant.hpp` L154](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L154) · [FP32 缩放 L376](../../../../../include/catccos/comm/block/block_per_tensor_dequant.hpp#L376) · `Catlass::Epilogue::Block`

### 功能说明

将累加矩阵 C 按列反量化，结果写入 D。

### 函数原型

```cpp
void operator()(
    GemmCoord const& blockShapeMNK, GemmCoord const& blockCoordMNK, GemmCoord const& actualBlockShapeMNK,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC, Callback&& callback = Callback{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShapeMNK` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `blockCoordMNK` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。当前任务的块坐标，以块为单位。 |
| `actualBlockShapeMNK` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM 中当前 INT32 累加块的读取位置。 |
| `layoutBlockC` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `callback` | `Callback&& = Callback{}` | 在处理非空 K 维的块前调用一次。若 K 维长度为 0，直接返回。 |

### 约束说明

`actualBlockShapeMNK.k()` 为 0 时直接返回。`gmBlockC` 应指向当前块，尾块传入实际形状。

### 调用示例

```cpp
// 矩阵乘完成后，对当前块逐列乘 scale 并写回 D。
epilogue(blockShapeMNK, blockCoordMNK, actualBlockShapeMNK, gmBlockC, layoutBlockC);
```
