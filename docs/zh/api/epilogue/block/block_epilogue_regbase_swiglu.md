# BlockEpilogue （寄存器 SwiGLU）

[English](../../../../en/api/epilogue/block/block_epilogue_regbase_swiglu.md)

> [代码位置](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Dispatch FFN Combine 算子的 Block 层 SwiGLU 激活实现，适用于 Ascend 950PR&950DT 系列产品 平台。

适用算子　Ascend 950 Dispatch FFN Combine　·　模型类型　MoE

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | 选择后处理策略、输入输出类型和分块方式。 |
| [`Params`](#params) | 设置输入 Tile 宽度，行数由策略决定。 |
| [`ComputeFromUb`](#computefromub) | 在 UB 中逐元素计算 `dstTensor = SiLU(firstTensor) × secondTensor`。 |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | 为 BF16 输入和激活结果分配 UB 缓冲区，初始化流水事件。 |
| [`UpdateParams`](#updateparams) | 切换到下一块数据的运行参数，复用已分配的核内资源。 |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | 将输入每行等分为两路，计算 `SiLU`(前半行) × 后半行 并写回 GM。 |

## 模板参数

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**源码** [`block_epilogue_regbase_swiglu.hpp` L93](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L93)

### 功能说明

为 Ascend 950 上的 BF16 数据选择寄存器级 SwiGLU。输入在 UB 时直接调用静态方法，输入在 GM 时通过对象执行搬入、计算和写回。

**继承关系** `Catlass::Epilogue::Block::BlockEpilogue` 的类模板偏特化，无显式基类。首个模板实参由[后处理策略](../dispatch_policy.md)指定。

### 函数原型

```cpp
template <
    uint32_t UB_STAGES_, uint32_t TILE_M_, class CType_, class DType_, class TileCopy_, class EpilogueTileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAscend950RegBaseSwiglu<UB_STAGES_, TILE_M_>, CType_, DType_, TileCopy_,
    EpilogueTileSwizzle_>;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 缓冲槽数，取 1 或 2。 |
| `TILE_M_` | `uint32_t`（策略默认 1） | 每个 Tile 的行数，须大于 0。 |
| `CType_` | `class` | 输入矩阵类型，元素须为 `bfloat16_t`。 |
| `DType_` | `class` | 输出矩阵类型，元素须为 `bfloat16_t`。 |
| `TileCopy_` | `class` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `EpilogueTileSwizzle_` | `class` | 后处理在一个块内遍历 Tile 的顺序。 |

### 约束说明

`EpilogueAscend950RegBaseSwiglu` 的第二个参数 `TILE_M_` 默认为 1，其余参数均须指定。`UB_STAGES_` 取 1 或 2，`TILE_M_` 大于 0。仅 `__NPU_ARCH__ == 3510` 的分支执行寄存器计算。

### 调用示例

```cpp
// Dispatch FFN Combine 使用两级缓冲，每个 Tile 最多处理 8 行。
using Policy = Catccos::Epilogue::EpilogueAscend950RegBaseSwiglu<2, 8>;
using SwigluBlock = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, CType, SwigluDType, SwigluTileCopy, SwigluTileScheduler>;
```

[算子实例化](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h#L167)

## 运行参数

<a id="runtime-params"></a>

### `Params`

**源码** [`block_epilogue_regbase_swiglu.hpp` L119](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L119)

### 功能说明

为从 GM 读入的 SwiGLU Tile 指定输入宽度。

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
| `tileShape` | `MatrixCoord` | `[行数, 列数]`，二维，每维 `uint32_t`。通过 `Params(tileShape_)` 构造时，行数取 `TILE_M_`，列数取 `tileShape_.column()`。 |

### 约束说明

传入正偶数列。构造时忽略传入的行数，实际行数来自策略中的 `TILE_M_`。

### 调用示例

```cpp
// 输入 Tile 的列数为 256，输出为 128 列。
typename SwigluBlock::Params tileParams{{SwigluBlock::TILE_M, 256}};
```

## 接口说明

### `ComputeFromUb`

**源码** [`block_epilogue_regbase_swiglu.hpp` L130](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L130)

### 功能说明

对已经在 UB 中的两路数据逐元素计算 `dstTensor = SiLU(firstTensor) × secondTensor`。中间计算使用 FP32，结果写回 BF16 的 UB 张量。

### 函数原型

```cpp
CATLASS_DEVICE static void ComputeFromUb(
    AscendC::LocalTensor<ElementD> dstTensor, AscendC::LocalTensor<ElementC> firstTensor,
    AscendC::LocalTensor<ElementC> secondTensor, uint16_t m, uint32_t h, uint32_t srcStride, uint32_t dstStride);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dstTensor` | `AscendC::LocalTensor<ElementD>` | UB 中存放 BF16 输出的张量。 |
| `firstTensor` | `AscendC::LocalTensor<ElementC>` | 第一路 BF16 输入，先计算 SiLU 激活值。 |
| `secondTensor` | `AscendC::LocalTensor<ElementC>` | 第二路 BF16 输入，与第一路的激活值逐元素相乘。 |
| `m` | `uint16_t` | 本次处理的有效行数。 |
| `h` | `uint32_t` | 每行参与门控激活的元素数。 |
| `srcStride` | `uint32_t` | 两路输入共用的行步长，以元素为单位。 |
| `dstStride` | `uint32_t` | 输出行步长，以元素为单位。 |

### 约束说明

两路输入和输出都使用 BF16。`srcStride` 和 `dstStride` 都以元素为单位，须覆盖每行的 `h` 个有效元素。调用方负责输入就绪和输出消费间的流水同步。

### 调用示例

```cpp
// 上游已把门控和上投影结果写到 UB，直接复用门控区存放输出。
auto ubOut = ubGate;
SwigluBlock::ComputeFromUb(ubOut, ubGate, ubUp, tileM, tileN, kUbTileNAlign, kUbTileNAlign);
```

[在 UB 中执行激活](../../../../../examples/aux_ops/ascend950_swiglu_from_ub.h#L181)

### `BlockEpilogue`

**源码** [`block_epilogue_regbase_swiglu.hpp` L155](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L155)

### 功能说明

为从 GM 读入的 BF16 输入和激活结果分配 UB 缓冲区，初始化输入和输出流水事件。

### 函数原型

```cpp
CATLASS_DEVICE BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag> const&` | 当前核的 UB 缓冲区资源。 |
| `params` | `Params const&` | 指定输入 Tile 的形状，行数由 `TILE_M_` 决定。 |

### 约束说明

输入 Tile 列数取正偶数。每级输入区容纳 `TILE_M_ × 输入列数` 个元素，输出区容纳其一半。两区分别按 32 B 对齐，所有级的总量须能放入本核 UB。

### 调用示例

```cpp
// 输入在 GM 时，先按编译期的 Tile 行数和当前输入宽度初始化。
SwigluBlock swiglu(resource, tileParams);
```

### `UpdateParams`

**源码** [`block_epilogue_regbase_swiglu.hpp` L191](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L191)

### 功能说明

替换对象保存的 [`Params`](#updateparams)，后续调用按新参数计算。不会重新分配 UB 或初始化事件。

### 函数原型

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 指定输入 Tile 的形状，行数由 `TILE_M_` 决定。 |

### 约束说明

行数由 `TILE_M_` 指定。新的列数须为正偶数，并且不能超过构造时预留的输入宽度。

### 调用示例

```cpp
// 使用更窄的输入块，行数仍由策略决定。
typename SwigluBlock::Params nextTile{{SwigluBlock::TILE_M, 128}};
swiglu.UpdateParams(nextTile);
```

### `BlockEpilogue::operator()`

**源码** [`block_epilogue_regbase_swiglu.hpp` L194](../../../../../include/catccos/epilogue/block/block_epilogue_regbase_swiglu.hpp#L194)

### 功能说明

从 GM 搬入 Tile，按行计算 `SiLU`(前半行) × 后半行，写回 `gmBlockD`。输出保留行数，列数减半。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutBlockC,
    AscendC::GlobalTensor<ElementD> const& gmBlockD, LayoutC const& layoutBlockD,
    MatrixCoord const& actualBlockShape, Callback&& callback = Callback{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | GM 中矩阵乘结果 C 的读取起点。 |
| `layoutBlockC` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmBlockD` | `AscendC::GlobalTensor<ElementD> const&` | 后处理结果 D 的写入位置。 |
| `layoutBlockD` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `callback` | `Callback&& = Callback{}` | 处理第一个 Tile 前调用一次。 |

### 约束说明

传入的是输入块形状。每个有效 Tile 的列数必须为偶数。若每行前后两半分别存放门控和上投影，Tile 的列数应覆盖整行。

### 调用示例

```cpp
// 处理 8 行、每行 256 个输入，写回 8 × 128 个 BF16 元素。
Catlass::MatrixCoord inputShape{8, 256};
swiglu(gmBlockC, layoutBlockC, gmBlockD, layoutBlockD, inputShape);
```

## 样例与源码

- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)

直接依赖　[后处理策略选择](../dispatch_policy.md)
