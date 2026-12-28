# FixpipeBlockMmad (Preload)

[English](../../../../en/api/dgemm/block/block_mmad_preload_fixpipe.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，在矩阵乘期间预取下一块数据，通过 Fixpipe 写回结果。

适用算子　预取式 MatMul　·　模型类型　通用

**继承关系** `FixpipeBlockMmad` 是结构体模板，无显式基类。此实现通过下一块的张量和形状控制预取。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`FixpipeBlockMmad`](#fixpipeblockmmad) | 初始化预取 A、B 和写回反量化结果所需的缓冲区与事件。 |
| [`FixpipeBlockMmad::operator()`](#fixpipeblockmmadoperator) | 计算当前矩阵块，按下一块的信息预取输入。 |

## 模板参数

### [`FixpipeBlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp#L29)

```cpp
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_>
struct FixpipeBlockMmad;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | 选择架构、流水级数和实现特化的策略类型。 |
| `L1TileShape_` | `class` | L1 中矩阵乘分块的 `[M, N, K]`。 |
| `L0TileShape_` | `class` | L0 中单次乘加分块的 `[M, N, K]`。 |
| `AType_` | `class` | 左矩阵 A 的类型。 |
| `BType_` | `class` | 右矩阵 B 的类型。 |
| `CType_` | `class` | 输出矩阵 C 的元素和布局类型，布局须为 `Catlass::layout::RowMajor`。 |

## 接口说明

### `FixpipeBlockMmad`

**源码** [`block_mmad_preload_fixpipe.hpp` L104](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp#L104)

### 功能说明

初始化预取 A、B 和写回反量化结果所需的缓冲区与事件。

### 函数原型

```cpp
CATLASS_DEVICE FixpipeBlockMmad(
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
// 在矩阵乘循环前，用当前核的资源构造预取块。BlockMmad 为选定的 FixpipeBlockMmad 类型。
BlockMmad blockMmad(resource);
```

### `FixpipeBlockMmad::operator()`

**源码** [`block_mmad_preload_fixpipe.hpp` L147](../../../../../include/catccos/dgemm/block/block_mmad_preload_fixpipe.hpp#L147)

### 功能说明

计算当前矩阵块，按下一块的信息预取输入。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementScale> const& gmBlockS,
    Catlass::layout::VectorLayout const& layoutScale,
    AscendC::GlobalTensor<ElementA> const& gmNextBlockA,
    AscendC::GlobalTensor<ElementB> const& gmNextBlockB, GemmCoord const& actualShape,
    GemmCoord const& actualShapeNext, bool isFirstBlock, bool hasNextBlock);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmBlockA` | `AscendC::GlobalTensor<ElementA> const&` | 左矩阵 A 的当前输入块。 |
| `layoutA` | `LayoutA const&` | 左矩阵 A 的布局，用于定位当前 M、K 子块。 |
| `gmBlockB` | `AscendC::GlobalTensor<ElementB> const&` | 右矩阵 B 的当前输入块。 |
| `layoutB` | `LayoutB const&` | 右矩阵 B 的布局，用于定位当前 K、N 子块。 |
| `gmBlockC` | `AscendC::GlobalTensor<ElementC> const&` | 当前结果块 C 在 GM 中的写入起点。 |
| `layoutC` | `LayoutC const&` | 输出矩阵 C 的行主序布局，提供写回步长。 |
| `gmBlockS` | `AscendC::GlobalTensor<ElementScale> const&` | GM 中逐输出通道的反量化缩放因子。 |
| `layoutScale` | `Catlass::layout::VectorLayout const&` | 缩放向量的布局，当前块按有效输出列数读取。 |
| `gmNextBlockA` | `AscendC::GlobalTensor<ElementA> const&` | 下一块左矩阵 A 的预取起点。 |
| `gmNextBlockB` | `AscendC::GlobalTensor<ElementB> const&` | 下一块右矩阵 B 的预取起点。 |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `actualShapeNext` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。下一块的实际有效尺寸。 |
| `isFirstBlock` | `bool` | 首块传 `true`，加载本块首个 K 分片。后续块复用上一块预取的数据。 |
| `hasNextBlock` | `bool` | 还有下一块时传 `true`，在本块最后一次 K 迭代时预取下一块的首个 K 分片。 |

### 约束说明

仅在下一块的输入和形状都有效时设置 `hasNextBlock`。C 为行主序。

### 调用示例

```cpp
// 当前块执行乘加，按下一块的有效范围安排预取。
blockMmad(
    gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, gmBlockS, layoutScale, gmNextBlockA,
    gmNextBlockB, actualShape, actualShapeNext, isFirstBlock, hasNextBlock);
```

引用此文件　[AllGather MatMul Dequant](../kernel/allgather_matmul_dequant.md)
