# BlockEpilogue （按 Token 反量化与 SwiGLU）

[English](../../../../en/api/epilogue/block/block_epilogue_per_token_dequant_swiglu.md)

> [代码位置](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

对矩阵乘结果执行 SwiGLU。带逐 Token 缩放因子的特化先反量化，再计算激活值。

适用算子　Dispatch GMM SwiGLU、Dispatch GMM Dequant SwiGLU、Dispatch FFN Combine　·　模型类型　MoE

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | 选择后处理策略、输入输出类型和分块方式。 |
| [`Params`](#params) | 设置 SwiGLU 输入 Tile 的大小。 |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | 按输入 Tile 形状分配 SwiGLU 计算所需的 UB 缓冲区。 |
| [`UpdateParams`](#updateparams) | 切换到下一块数据的运行参数，复用已分配的核内资源。 |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | 将每个 Tile 分成两半，计算 `SiLU(前半部分) × 后半部分`，输出列数减半。 |

## 模板参数

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**源码** [`block_epilogue_per_token_dequant_swiglu.hpp` L24](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L24) · [L190](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L190)

### 功能说明

为专家矩阵乘结果选择 SwiGLU 后处理。带缩放的版本在 `CType_` 与 `DType_` 之间增加一组 FP32 缩放因子的类型。

**继承关系** `Catlass::Epilogue::Block::BlockEpilogue` 的类模板偏特化，无显式基类。首个模板实参由[后处理策略](../dispatch_policy.md)指定。

### 函数原型

```cpp
// 直接执行 SwiGLU。
template <uint32_t UB_STAGES_, class CType_, class DType_, class TileCopy_, class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<UB_STAGES_>, CType_, DType_, TileCopy_,
    EpilogueTileSwizzle_>;

// 先按 Token 反量化，再执行 SwiGLU。
template <
    uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileCopy_,
    class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<UB_STAGES_>, CType_,
    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileCopy_, EpilogueTileSwizzle_>;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数，取 1 或 2。 |
| `CType_` | `class` | 矩阵乘结果 C 的类型。 |
| `LayoutPerTokenScale_` | `class` | 仅带缩放因子的特化使用，指定 FP32 缩放向量的布局。 |
| `DType_` | `class` | 后处理输出 D 的元素及布局类型。 |
| `TileCopy_` | `class` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `EpilogueTileSwizzle_` | `class` | 后处理在一个块内遍历 Tile 的顺序。 |

### 约束说明

两种特化的模板参数均无默认值。`UB_STAGES_` 取 1 或 2。样例按行主序存放输入，使用水平 Tile 调度。

### 调用示例

```cpp
// 同一个策略按模板实参区分是否需要逐 Token 反量化。
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<1>;
using Scale = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
using SwigluBlock = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, DType, TileCopy, TileScheduler>;
using DequantSwigluBlock = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, Scale, DType, TileCopy, TileScheduler>;
```

[算子实例化](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h#L65)

## 运行参数

<a id="runtime-params"></a>

### `Params`

**源码** [`block_epilogue_per_token_dequant_swiglu.hpp` L47](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L47) · [L217](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L217)

### 功能说明

指定每次从 GM 读入的 SwiGLU 输入 Tile 大小。

**继承关系** `BlockEpilogue` 的嵌套结构体，无显式基类。

### 函数原型

```cpp
CATLASS_DEVICE Params();
CATLASS_DEVICE Params(MatrixCoord const& tileShape_);
```

### 参数说明

构造参数去掉末尾的 `_` 后对应下表中的同名字段。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tileShape` | `MatrixCoord` | `[行数, 列数]`，二维，每维 `uint32_t`。列数应为偶数，以便将输入均分为两路。 |

### 约束说明

使用行主序的门控输入时，每个 Tile 取一整行，列数为正偶数。带缩放的特化只为一行分配 UB。

### 调用示例

```cpp
// 读入一行 256 个值，前后各 128 个值组成两路输入。
typename DequantSwigluBlock::Params tileParams{{1, 256}};
```

## 接口说明

### `BlockEpilogue`

**源码** [`block_epilogue_per_token_dequant_swiglu.hpp` L58](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L58) · [L228](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L228)

### 功能说明

按 `params.tileShape` 划分两路输入、激活中间结果和输出的 UB 工作区。两种特化使用相同的构造方式。

### 函数原型

```cpp
CATLASS_DEVICE BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | 当前核的 UB 缓冲区资源。 |
| `params` | `Params const&` | 指定输入 Tile 的行数和列数。 |

### 约束说明

输入列数必须能均分为两路。带缩放的特化只按一行的宽度申请每级 UB，使用 `[1, 输入总列数]` 作为 Tile 形状。

### 调用示例

```cpp
// 每个 Token 单独用一个缩放因子，按整行构造后处理对象。
DequantSwigluBlock dequantSwiglu(resource, tileParams);
```

[逐行处理示例](../../../../../examples/aux_ops/group_dequant_swiglu.h#L101)

### `UpdateParams`

**源码** [`block_epilogue_per_token_dequant_swiglu.hpp` L94](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L94) · [L267](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L267)

### 功能说明

替换对象保存的 [`Params`](#updateparams)，后续调用按新参数计算。不会重新分配 UB 或初始化事件。

### 函数原型

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 指定输入 Tile 的行数和列数。 |

### 约束说明

新 Tile 不可超过构造时为各个缓冲区预留的容量。应保持单行布局和偶数列。

### 调用示例

```cpp
// 将输入宽度从 256 缩小到 128，复用原有 UB。
typename DequantSwigluBlock::Params nextTile{{1, 128}};
dequantSwiglu.UpdateParams(nextTile);
```

### `BlockEpilogue::operator()`

**源码** [`block_epilogue_per_token_dequant_swiglu.hpp` L97](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L97) · [L270](../../../../../include/catccos/epilogue/block/block_epilogue_per_token_dequant_swiglu.hpp#L270)

### 功能说明

每个 Tile 分成等长的两段，计算 `SiLU(前半段) × 后半段` 并写到 `gmBlockD`。带缩放的特化先将两段都乘以当前 Token 的缩放因子。

### 函数原型

```cpp
// 直接激活。
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementD> const& gmBlockD, LayoutC const& layoutBlockD,
    MatrixCoord const& actualBlockShape, Callback&& callback = Callback{});

// 反量化后再激活。
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementPerTokenScale> const& gmBlockPerTokenScale,
    LayoutPerTokenScale const& layoutBlockPerTokenScale, AscendC::GlobalTensor<ElementD> const& gmBlockD,
    LayoutC const& layoutBlockD, MatrixCoord const& actualBlockShape, Callback&& callback = Callback{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM 中矩阵乘结果 C 的读取起点。 |
| `layoutBlockC` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmBlockD` | `AscendC::GlobalTensor<ElementD> const&` | GM 中激活结果 D 的写入起点，输出列数为输入的一半。 |
| `layoutBlockD` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `callback` | `Callback&& = Callback{}` | 处理第一个 Tile 前调用一次。 |
| `gmBlockPerTokenScale` | `AscendC::GlobalTensor<ElementPerTokenScale> const&` | 按行连续排列的 `float` 缩放因子。 |
| `layoutBlockPerTokenScale` | `LayoutPerTokenScale const&` | 缩放向量布局。当前实现用 Tile 的行偏移直接读取缩放因子，未使用此参数。 |

### 约束说明

两段按连续元素数均分。按行放置两路输入时，Tile 取一整行，输入列数为偶数，输出列数减半。带缩放的特化从 Tile 起始行只读一个缩放因子，`gmBlockPerTokenScale` 须指向当前块首行。

### 调用示例

```cpp
// 无缩放时，直接传入矩阵乘结果和输出块。
swiglu(gmBlockC, layoutBlockC, gmBlockD, layoutBlockD, actualBlockShape);

// 带缩放时，额外传入当前专家对应的逐 Token 向量。
dequantSwiglu(gmBlockC, layoutBlockC, gmBlockPerTokenScale, layoutBlockPerTokenScale,
              gmBlockD, layoutBlockD, actualBlockShape);
```

[直接激活](../../../../../examples/aux_ops/group_swiglu.h#L155) · [带缩放的激活](../../../../../examples/aux_ops/group_dequant_swiglu.h#L145)

## 样例与源码

- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h)
- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h)

直接依赖　[后处理策略选择](../dispatch_policy.md)
