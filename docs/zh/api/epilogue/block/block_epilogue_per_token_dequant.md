# BlockEpilogue （按 Token 反量化）

[English](../../../../en/api/epilogue/block/block_epilogue_per_token_dequant.md)

> [代码位置](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

MatMul Dequant ReduceScatter Write 算子的 Block 层逐 Token 反量化实现，适用于 Atlas A2 / Atlas A3 平台。

适用算子　MatMul Dequant ReduceScatter　·　模型类型　Dense

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | 选择后处理策略、输入输出类型和分块方式。 |
| [`Params`](#params) | 指定逐列和逐 Token 的缩放向量。 |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | 初始化输入、两组缩放因子、中间结果和输出的 UB 缓冲区。 |
| [`UpdateParams`](#updateparams) | 切换到下一块数据的运行参数，复用已分配的核内资源。 |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | 对矩阵乘结果应用逐列及逐 Token 缩放并写回。 |

## 模板参数

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**源码** [`block_epilogue_per_token_dequant.hpp` L27](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L27)

### 功能说明

在 ReduceScatter 写回前，将 Int32 矩阵乘结果按列和按 Token 反量化。

**继承关系** `Catlass::Epilogue::Block::BlockEpilogue` 的类模板偏特化，无显式基类。首个模板实参由[后处理策略](../dispatch_policy.md)指定。

### 函数原型

```cpp
template <
    uint32_t UB_STAGES_, class CType_, class LayoutScale_, class LayoutPerTokenScale_, class DType_,
    class TileRowBroadcastMul_, class TileBroadcastOneBlk_, class TileOneBlkColumnBroadcastMul_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantWithDst<UB_STAGES_>, CType_, Gemm::GemmType<float, LayoutScale_>,
    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileRowBroadcastMul_, TileBroadcastOneBlk_,
    TileOneBlkColumnBroadcastMul_, TileCopy_, EpilogueTileSwizzle_>;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `CType_` | `class` | 行主序输入矩阵，元素类型为 `int32_t`。 |
| `LayoutScale_` | `class` | 逐列缩放因子布局，须为 `layout::VectorLayout`。 |
| `LayoutPerTokenScale_` | `class` | 逐 Token 缩放因子布局，须为 `layout::VectorLayout`。 |
| `DType_` | `class` | 行主序输出矩阵，元素类型为 `half` 或 `bfloat16_t`。 |
| `TileRowBroadcastMul_` | `class` | 将逐列缩放向量广播到各行，与输入逐元素相乘。 |
| `TileBroadcastOneBlk_` | `class` | 将每行的缩放因子广播至一个数据块。 |
| `TileOneBlkColumnBroadcastMul_` | `class` | 将已广播的逐行缩放因子应用到各列。 |
| `TileCopy_` | `class` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `EpilogueTileSwizzle_` | `class` | 后处理在一个块内遍历 Tile 的顺序。 |

### 约束说明

模板参数均无默认值。两种广播乘使用相同的 `TileShape`，行数等于 `TileBroadcastOneBlk_::COMPUTE_LENGTH`。各级输入、输出和 FP32 中间结果总量须能放入 UB。

### 调用示例

```cpp
// 两个 FP32 向量分别提供列和行缩放因子。
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantWithDst<2>;
using Scale = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
using Dequant = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, Scale, Scale, DType, TileRowBroadcastMul,
    TileBroadcastOneBlk, TileOneBlkColumnBroadcastMul, TileCopy, EpilogueTileSwizzle>;
```

[算子实例化](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L93)

## 运行参数

<a id="runtime-params"></a>

### `Params`

**源码** [`block_epilogue_per_token_dequant.hpp` L86](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L86)

### 功能说明

保存整张矩阵的列缩放和行缩放向量。

**继承关系** `BlockEpilogue` 的嵌套结构体，无显式基类。

### 函数原型

```cpp
CATLASS_HOST_DEVICE Params();
CATLASS_HOST_DEVICE Params(
    __gm__ ElementScale* ptrScale_, LayoutScale const& layoutScale_,
    __gm__ ElementPerTokenScale* ptrPerTokenScale_,
    LayoutPerTokenScale const& layoutPerTokenScale_);
```

### 参数说明

构造参数去掉末尾的 `_` 后对应下表中的同名字段。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ptrScale` | `__gm__ ElementScale* = nullptr` | GM 中逐列缩放向量的起点，每列一个 `float`。 |
| `layoutScale` | `LayoutScale` | 逐列缩放向量的布局，用列号定位元素。 |
| `ptrPerTokenScale` | `__gm__ ElementPerTokenScale* = nullptr` | GM 中逐 Token 缩放向量的起点，每行一个 `float`。 |
| `layoutPerTokenScale` | `LayoutPerTokenScale` | 逐 Token 缩放向量的布局，用行号定位元素。 |

### 约束说明

默认构造时指针为空。对 `[M, N]` 矩阵执行反量化前，逐列和逐 Token 向量分别要覆盖 N 列和 M 行。

### 调用示例

```cpp
// 以完整矩阵的行列数描述两组 FP32 缩放因子。
typename Dequant::Params scales{
    ptrScale, Catlass::layout::VectorLayout{n},
    ptrPerTokenScale, Catlass::layout::VectorLayout{m}};
```

## 接口说明

### `BlockEpilogue`

**源码** [`block_epilogue_per_token_dequant.hpp` L107](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L107)

### 功能说明

初始化输入、两组缩放向量、中间结果和输出的 UB 缓冲区以及对应流水事件。

### 函数原型

```cpp
CATLASS_DEVICE BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params = Params{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | 当前核的 UB 缓冲区资源。 |
| `params` | `Params const& = Params{}` | 逐列和逐 Token 缩放向量的地址及布局。 |

### 约束说明

各级 Tile 工作区要同时放入本核 UB。使用默认 `Params{}` 构造时，在首次计算前通过 [`UpdateParams`](#updateparams) 传入实际缩放向量。

### 调用示例

```cpp
// 在 ReduceScatter 分块循环外，绑定当前矩阵的两组缩放因子。
Dequant dequantEpilogue(resource, params.dequantParams);
```

[反量化初始化](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L288)

### `UpdateParams`

**源码** [`block_epilogue_per_token_dequant.hpp` L160](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L160)

### 功能说明

替换对象保存的 [`Params`](#updateparams)，后续调用按新参数计算。不会重新分配 UB 或初始化事件。

### 函数原型

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 逐列和逐 Token 缩放向量的地址及布局。 |

### 约束说明

两组缩放向量的类型和布局须与当前特化一致。切换向量时，块偏移也要以新的向量起点为准。

### 调用示例

```cpp
// 下一张矩阵使用另一组列缩放和逐 Token 缩放向量。
dequantEpilogue.UpdateParams(scales);
```

### `BlockEpilogue::operator()`

**源码** [`block_epilogue_per_token_dequant.hpp` L163](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant.hpp#L163)

### 功能说明

对每个元素计算 `C[i, j] × ptrScale[j] × ptrPerTokenScale[i]`，再转换到输出类型并写入 `gmBlockD`。`i`、`j` 为完整矩阵的行号和列号。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    MatrixCoord const& blockOffset, MatrixCoord const& actualBlockShape,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementD> const& gmBlockD, LayoutD const& layoutBlockD, Callback&& callback = Callback{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | 当前块在完整矩阵中的 `[行偏移, 列偏移]`（二维，每维 `uint32_t`），用于定位两个缩放向量。 |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM 中当前输入块的起点，读取时仅叠加块内偏移。 |
| `layoutBlockC` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmBlockD` | `AscendC::GlobalTensor<ElementD> const&` | GM 中当前输出块的起点，写入时仅叠加块内偏移。 |
| `layoutBlockD` | `LayoutD const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `callback` | `Callback&& = Callback{}` | 由上层传入的回调，用于衔接前后两段流水。 |

### 约束说明

`gmBlockC` 和 `gmBlockD` 都从当前块的起点开始。`blockOffset` 仅用于定位两组缩放向量，须包含目的卡对应的全局行偏移。

### 调用示例

```cpp
// 把目标卡的起始行计入缩放向量偏移，将反量化结果写入对称区。
dequantEpilogue(blockOffsetDst + targetRankOffset, actualCommBlockShape,
                gmBlockC, layoutBlockC, gmBlockSymmetric, layoutBlockSymmetric);
```

[ReduceScatter 前的写回](../../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L339)

## 样例与源码

- [`matmul_dequant_reduce_scatter_write`](../../../../../examples/matmul_dequant_reduce_scatter_write/README.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)
