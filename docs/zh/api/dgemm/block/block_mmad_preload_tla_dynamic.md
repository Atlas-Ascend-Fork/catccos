# BlockMmadTlaDynamic

[English](../../../../en/api/dgemm/block/block_mmad_preload_tla_dynamic.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，根据实际块形状预取下一块矩阵并执行乘加。

适用算子　浅融合 MatMul AllReduce、MatMul ReduceScatter　·　模型类型　Dense

**继承关系** `BlockMmadTlaDynamic` 针对 `MmadAtlasA2Preload` 做偏特化，无显式基类。主模板拒绝不支持的策略。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockMmadTlaDynamic`](#blockmmadtladynamic) | 按传入的 L1 分块形状分配核内缓冲区，初始化预取流水事件。 |
| [`BlockMmadTlaDynamic::operator()`](#blockmmadtladynamicoperator) | 根据本轮实际形状执行矩阵乘，预取下一块。 |

## 模板参数

### [`BlockMmadTlaDynamic`](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp#L28)

```cpp
template <
    class DispatchPolicy, class ElementA, class ElementB, class ElementC, class ElementBias, class TileCopy,
    class TileMmad =
        Gemm::Tile::TileMmadTla<typename DispatchPolicy::ArchTag, ElementA, typename TileCopy::LayoutTagL1A> >
struct BlockMmadTlaDynamic;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DispatchPolicy` | `class` | 本文件实现 `MmadAtlasA2Preload<ENABLE_UNIT_FLAG_, ENABLE_SHUFFLE_K_>` 特化。 |
| `ElementA` | `class` | 左矩阵 A 的张量类型，提供 `Element` 和 `Layout`。 |
| `ElementB` | `class` | 右矩阵 B 的张量类型，提供 `Element` 和 `Layout`。 |
| `ElementC` | `class` | 输出矩阵 C 的张量类型，布局须为行主序。 |
| `ElementBias` | `class` | 保留的偏置类型参数，当前特化的 `operator()` 不接收偏置张量。 |
| `TileCopy` | `class` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `TileMmad` | `class = Gemm::Tile::TileMmadTla<typename DispatchPolicy::ArchTag, ElementA, typename TileCopy::LayoutTagL1A>` | 执行一次矩阵乘加的 Tile 模板。 |

## 接口说明

### `BlockMmadTlaDynamic`

**源码** [`block_mmad_preload_tla_dynamic.hpp` L86](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp#L86)

### 功能说明

按传入的 L1 分块形状分配核内缓冲区，初始化预取流水事件。

### 函数原型

```cpp
CATLASS_DEVICE BlockMmadTlaDynamic(
    GemmCoord const& l1TileShape_, Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `l1TileShape_` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。L1 缓冲区每次处理的矩阵乘块大小。 |
| `resource` | `Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `l1BufAddrStart` | `uint32_t = 0` | 本核 L1 缓冲区起始偏移，以字节为单位。 |

### 约束说明

计算块使用当前核的 `resource`，各级缓冲区须容纳配置的分块和流水级数。

### 调用示例

```cpp
// 在计算循环前，用设备配置选定的 BlockMmadTlaDynamic 类型初始化核内资源。
BlockMmad blockMmad(l1TileShape, resource);
```

### `BlockMmadTlaDynamic::operator()`

**源码** [`block_mmad_preload_tla_dynamic.hpp` L146](../../../../../include/catccos/dgemm/block/block_mmad_preload_tla_dynamic.hpp#L146)

### 功能说明

根据本轮实际形状执行矩阵乘，预取下一块。

### 函数原型

```cpp
template <class TensorA, class TensorB, class TensorC>
CATLASS_DEVICE void operator()(
    TensorA& tensorA, TensorB& tensorB, TensorC& tensorC, TensorA& tensorNextA,
    TensorB& tensorNextB, GemmCoord const& actualShape, GemmCoord const& actualShapeNext,
    bool isFirstBlock, bool hasNextBlock);
```

### 参数说明

**模板参数** `TensorA`、`TensorB`、`TensorC` 分别由 A、B、C 的张量实参推导。下一块 A、B 的张量类型须与当前块一致。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tensorA` | `TensorA&` | 左矩阵 A 的当前输入块。 |
| `tensorB` | `TensorB&` | 右矩阵 B 的当前输入块。 |
| `tensorC` | `TensorC&` | 计算结果 C 的写回位置。 |
| `tensorNextA` | `TensorA&` | 下一块左矩阵 A 的预取起点。 |
| `tensorNextB` | `TensorB&` | 下一块右矩阵 B 的预取起点。 |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `actualShapeNext` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。下一块的实际有效尺寸。 |
| `isFirstBlock` | `bool` | 首块传 `true`，加载本块首个 K 分片。后续块复用上一块预取的数据。 |
| `hasNextBlock` | `bool` | 还有下一块时传 `true`，在本块最后一次 K 迭代时预取下一块的首个 K 分片。 |

### 约束说明

当前块和预取块分别传实际形状。C 为行主序，末块应关闭预取。

### 调用示例

```cpp
// 当前块执行乘加，按下一块的有效范围安排预取。
blockMmad(
    tensorA, tensorB, tensorC, tensorNextA, tensorNextB, actualShape, actualShapeNext, isFirstBlock,
    hasNextBlock);
```

## 样例与源码

- [`matmul_allreduce_shallow_fusion`](../../../../../examples/matmul_allreduce_shallow_fusion/README.md) · [`matmul_allreduce_shallow_fusion_device.h`](../../../../../examples/matmul_allreduce_shallow_fusion/matmul_allreduce_shallow_fusion_device.h)
- [`matmul_reduce_scatter_shallow_fusion`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/README.md) · [`matmul_reduce_scatter_shallow_fusion_device.h`](../../../../../examples/matmul_reduce_scatter_shallow_fusion/matmul_reduce_scatter_shallow_fusion_device.h)
