# CommBlock (To Local Memory)

[English](../../../../en/api/comm/block/comm_block_to_local_mem.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，将共享区中的数据块读入本卡输出区。

适用算子　共享区结果回收　·　模型类型　通用

**继承关系** 以 `AtlasA2CommToLocalMem` 为策略的 [`CommBlock`](comm_block.md) 偏特化。`Params` 是 `ParamsBase<IsDynamic>` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlock`](#commblock) | 保存共享区布局和 GEMM 块映射，准备接收使用的 UB 缓冲槽。 |
| [`AllocEventID`](#alloceventid) | 分配搬运流水使用的事件编号。 |
| [`ReleaseEventID`](#releaseeventid) | 释放本块使用的事件编号。 |
| [`CommBlock::operator()`](#commblockoperator) | 将共享区内对应的计算结果读入本卡。 |

## 模板参数

```cpp
template <
    uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_, class TileRemoteCopy_,
    class TileSwizzle_, class GemmRemapper_>
class CommBlock<
    AtlasA2CommToLocalMem<UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_, TileSwizzle_,
    GemmRemapper_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L30)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 本卡矩阵 C 的元素类型和布局，在本接口中用于接收数据。 |
| `DstType_` | `class` | 共享区中的元素类型和布局，在本接口中用于读取数据。 |
| `BlockShape_` | `class` | 通信块的静态行列数。 |
| `TileRemoteCopy_` | `class` | 单个 Tile 的远端读写实现，决定搬运方向。 |
| `TileSwizzle_` | `class` | 块内 Tile 的遍历顺序。 |
| `GemmRemapper_` | `class` | 将矩阵乘结果坐标转换为通信区坐标的类型。 |

## 运行参数

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L69)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `shmemPtr` | `__gm__ ElementDst* = nullptr` | 当前卡的对称内存基址。 |
| `shmemLayout` | `LayoutDst` | 当前张量或共享区的形状与步长。 |
| `gemmRemapper` | `GemmRemapper` | 矩阵乘块与通信缓冲区之间的坐标映射。 |
| `blockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `tileParams` | `TileParams` | Tile 层运行参数，包括动态有效形状等。 |

## 接口说明

### `CommBlock`

**源码** [`comm_block_to_local_mem.hpp` L99](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L99) · `Catccos::Comm::Block`

### 功能说明

保存共享区布局和 GEMM 块映射，准备接收使用的 UB 缓冲槽。

### 函数原型

```cpp
CommBlock(Catlass::Arch::Resource<ArchTag>& resource, Params const& params);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `params` | `Params const&` | 当前特化的配置，字段见本页的运行参数。 |

### 约束说明

共享区地址、共享矩阵布局和 GEMM 块映射必须配套，且在搬运完成之前保持有效。

### 调用示例

```cpp
// 按本卡的对称内存和矩阵乘映射配置读写。
BlockComm blockCopy(resource, params);
```

### `AllocEventID`

**源码** [`comm_block_to_local_mem.hpp` L110](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L110) · `Catccos::Comm::Block`

### 功能说明

分配搬运流水使用的事件编号。

### 函数原型

```cpp
void AllocEventID();
```

### 参数说明

无显式参数。

### 约束说明

仅在首次搬运前调用一次，确保同类事件编号此时未被其他流水占用。

### 调用示例

```cpp
// 将每个 UB 槽标记为可以开始搬运。
blockCopy.AllocEventID();
```

### `ReleaseEventID`

**源码** [`comm_block_to_local_mem.hpp` L120](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L120) · `Catccos::Comm::Block`

### 功能说明

释放本块使用的事件编号。

### 函数原型

```cpp
void ReleaseEventID();
```

### 参数说明

无显式参数。

### 约束说明

在末次搬运后配对调用，等待全部缓冲槽完成写回。

### 调用示例

```cpp
// 在本核的其他任务复用缓冲槽前收尾。
blockCopy.ReleaseEventID();
```

### `CommBlock::operator()`

**源码** [`comm_block_to_local_mem.hpp` L132](../../../../../include/catccos/comm/block/comm_block_to_local_mem.hpp#L132) · `Catccos::Comm::Block`

### 功能说明

将共享区内对应的计算结果读入本卡。

### 函数原型

```cpp
void operator()(
    MatrixCoord const& gemmBlockShape, MatrixCoord const& outputBlockOffset, MatrixCoord const& inputBlockOffset,
    MatrixCoord const& commBlockShape, AscendC::GlobalTensor<ElementSrc> const& gmC, LayoutSrc const& layoutC,
    uint32_t const& globalLoopIdx, uint32_t const& rankIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gemmBlockShape` | `MatrixCoord const&` | 矩阵乘块的标准形状 `[行数, 列数]`（二维，每维 `uint32_t`）。 |
| `outputBlockOffset` | `MatrixCoord const&` | `[行偏移, 列偏移]`，二维，每维 `uint32_t`。用于计算矩阵乘块内偏移。输出块的外层起点由 `globalLoopIdx` 重映射得到。 |
| `inputBlockOffset` | `MatrixCoord const&` | `[行偏移, 列偏移]`，二维，每维 `uint32_t`。共享区中的输入块起点，单位为元素。 |
| `commBlockShape` | `MatrixCoord const&` | 通信块的标准形状 `[行数, 列数]`（二维，每维 `uint32_t`），边界处按有效矩阵乘块裁剪。 |
| `gmC` | `AscendC::GlobalTensor<ElementSrc> const&` | 本卡 GM 中接收结果的目标矩阵。 |
| `layoutC` | `LayoutSrc const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `globalLoopIdx` | `uint32_t const&` | 展开后的任务序号，从 0 开始。 |
| `rankIdx` | `uint32_t const&` | 要读取的来源卡号。 |

### 约束说明

`globalLoopIdx` 须与 GEMM 块映射一致，块形状各维为正。偏移按元素计。

### 调用示例

```cpp
// 从共享区读取本核的结果块。
blockCopy(gemmBlockShape, outputBlockOffset, inputBlockOffset, commBlockShape,
          gmC, layoutC, globalLoopIdx, rankIdx);
```

引用此文件　[通信块模板入口](comm_block.md)
