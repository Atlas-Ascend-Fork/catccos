# BlockMmad (Optional Bias)

[English](../../../../en/api/dgemm/block/block_mmad_pingpong_optional_bias.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

MatMul Dequant ReduceScatter Write 算子的 Block 层可选偏置乘加实现，适用于 Atlas A2 / Atlas A3 平台。

适用算子　MatMul Dequant ReduceScatter　·　模型类型　Dense

**继承关系** 这是 `Catlass::Gemm::Block::BlockMmad` 对 `Catccos::Gemm::MmadAtlasA2PingpongOptionalBias` 策略的偏特化，无显式基类。策略类型本身继承 `Catlass::Gemm::MmadAtlasA2`。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockMmad`](#blockmmad) | 为 A、B 和可选偏置初始化核内缓冲区与流水事件。 |
| [`BlockMmad::operator()`](#blockmmadoperator) | 执行矩阵乘。若 `gmBias.GetPhyAddr()` 非空，则在初始化累加器时按列加偏置。 |

## 模板参数

### [`BlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp#L27)

```cpp
template <
    bool ENABLE_UNIT_FLAG_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_, class TileCopy_, class TileMmad_>
struct BlockMmad<
    Catccos::Gemm::MmadAtlasA2PingpongOptionalBias<ENABLE_UNIT_FLAG_>, L1TileShape_, L0TileShape_, AType_, BType_,
    CType_, BiasType_, TileCopy_, TileMmad_>;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ENABLE_UNIT_FLAG_` | `bool` | 是否用硬件标记协调矩阵乘与结果写回。 |
| `L1TileShape_` | `class` | L1 中矩阵乘分块的 `[M, N, K]`。 |
| `L0TileShape_` | `class` | L0 中单次乘加分块的 `[M, N, K]`。 |
| `AType_` | `class` | 左矩阵 A 的类型。 |
| `BType_` | `class` | 右矩阵 B 的类型。 |
| `CType_` | `class` | 输出矩阵 C 的元素和布局类型，布局须为 `Catlass::layout::RowMajor`。 |
| `BiasType_` | `class` | 偏置向量的类型，须提供 `Element` 和 `Layout`。 |
| `TileCopy_` | `class` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `TileMmad_` | `class` | 执行一次矩阵乘加的 Tile 模板。 |

## 接口说明

### `BlockMmad`

**源码** [`block_mmad_pingpong_optional_bias.hpp` L104](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp#L104)

### 功能说明

为 A、B 和可选偏置初始化核内缓冲区与流水事件。

### 函数原型

```cpp
CATLASS_DEVICE BlockMmad(Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `l1BufAddrStart` | `uint32_t = 0` | 本核 L1 缓冲区起始偏移，以字节为单位。 |

### 约束说明

计算块使用当前核的 `resource`，各级缓冲区须容纳配置的分块和流水级数。

### 调用示例

```cpp
// 在计算循环前，用设备配置选定的 BlockMmad 类型初始化核内资源。
BlockMmad blockMmad(resource);
```

### `BlockMmad::operator()`

**源码** [`block_mmad_pingpong_optional_bias.hpp` L157](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_optional_bias.hpp#L157)

### 功能说明

执行矩阵乘。若 `gmBias.GetPhyAddr()` 非空，则在初始化累加器时按列加偏置。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementBias> const& gmBias, Catlass::GemmCoord const& actualShape);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmA` | `AscendC::GlobalTensor<ElementA> const&` | 左矩阵 A 的当前输入块。 |
| `layoutA` | `LayoutA const&` | 左矩阵 A 的布局，用于定位当前 M、K 子块。 |
| `gmB` | `AscendC::GlobalTensor<ElementB> const&` | 右矩阵 B 的当前输入块。 |
| `layoutB` | `LayoutB const&` | 右矩阵 B 的布局，用于定位当前 K、N 子块。 |
| `gmC` | `AscendC::GlobalTensor<ElementC> const&` | 当前结果块 C 在 GM 中的写入起点。 |
| `layoutC` | `LayoutC const&` | 输出矩阵 C 的行主序布局，提供写回步长。 |
| `gmBias` | `AscendC::GlobalTensor<ElementBias> const&` | 按输出列提供的偏置向量。物理地址为 `nullptr` 时跳过偏置计算。 |
| `actualShape` | `Catlass::GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |

### 约束说明

C 为行主序。偏置元素不支持 `bfloat16_t`。有效块不能超过配置的分块大小。

### 调用示例

```cpp
// 按实际形状执行带偏置的乘加。
blockMmad(gmA, layoutA, gmB, layoutB, gmC, layoutC, gmBias, actualShape);
```

## 样例与源码

- [`matmul_dequant_reduce_scatter_write`](../../../../../examples/matmul_dequant_reduce_scatter_write/README.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)

直接依赖　[可选偏置计算策略](../dispatch_policy.md)
