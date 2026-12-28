# BiasFixpipeBlockMmad

[English](../../../../en/api/dgemm/block/block_mmad_pingpong_bias_fixpipe.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，执行带偏置的双缓冲矩阵乘并写回结果。

适用算子　带偏置与反量化的矩阵乘　·　模型类型　通用

**继承关系** `BiasFixpipeBlockMmad` 是结构体模板，无显式基类。通过模板参数组合矩阵类型、偏置及分块策略。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BiasFixpipeBlockMmad`](#biasfixpipeblockmmad) | 分配 A、B、偏置及逐通道缩放因子的核内缓冲区，初始化流水事件。 |
| [`BiasFixpipeBlockMmad::operator()`](#biasfixpipeblockmmadoperator) | 在双缓冲矩阵乘中叠加偏置，由 Fixpipe 写回。 |

## 模板参数

### [`BiasFixpipeBlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp#L29)

```cpp
template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_>
struct BiasFixpipeBlockMmad;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | 选择架构、流水级数和实现特化的策略类型。 |
| `L1TileShape_` | `class` | L1 中矩阵乘分块的 `[M, N, K]`。 |
| `L0TileShape_` | `class` | L0 中单次乘加分块的 `[M, N, K]`。 |
| `AType_` | `class` | 左矩阵 A 的类型。 |
| `BType_` | `class` | 右矩阵 B 的类型。 |
| `CType_` | `class` | 输出矩阵 C 的元素和布局类型，布局须为 `Catlass::layout::RowMajor`。 |
| `BiasType_` | `class` | 偏置向量的类型，须提供 `Element` 和 `Layout`。 |

## 接口说明

### `BiasFixpipeBlockMmad`

**源码** [`block_mmad_pingpong_bias_fixpipe.hpp` L111](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp#L111)

### 功能说明

分配 A、B、偏置及逐通道缩放因子的核内缓冲区，初始化流水事件。

### 函数原型

```cpp
CATLASS_DEVICE BiasFixpipeBlockMmad(
    Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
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
// 在计算循环前，用设备配置选定的 BiasFixpipeBlockMmad 类型初始化核内资源。
BlockMmad blockMmad(resource);
```

### `BiasFixpipeBlockMmad::operator()`

**源码** [`block_mmad_pingpong_bias_fixpipe.hpp` L161](../../../../../include/catccos/dgemm/block/block_mmad_pingpong_bias_fixpipe.hpp#L161)

### 功能说明

在双缓冲矩阵乘中叠加偏置，由 Fixpipe 写回。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementScale> const& gmBlockS,
    Catlass::layout::VectorLayout const& layoutScale,
    AscendC::GlobalTensor<ElementBias> const& gmBias, GemmCoord const& actualShape);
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
| `gmBlockS` | `AscendC::GlobalTensor<ElementScale> const&` | GM 中逐输出通道的反量化缩放因子。 |
| `layoutScale` | `Catlass::layout::VectorLayout const&` | 缩放向量的布局，当前块按有效输出列数读取。 |
| `gmBias` | `AscendC::GlobalTensor<ElementBias> const&` | 偏置输入，按输出列参与加法。 |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |

### 约束说明

输出 C 为行主序，缩放向量和偏置须覆盖本块的有效输出列。

### 调用示例

```cpp
// 按实际形状执行带偏置的乘加。
blockMmad(
    gmA, layoutA, gmB, layoutB, gmC, layoutC, gmBlockS, layoutScale, gmBias, actualShape);
```

引用此文件　[AllGather MatMul Dequant Bias](../kernel/allgather_matmul_dequant_bias.md)
