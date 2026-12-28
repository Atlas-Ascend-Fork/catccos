# CommBlock （远端分块搬运）

[English](../../../../en/api/comm/block/comm_block_remote_chunk_copy.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Dispatch GMM Dequant SwiGLU 算子的 Block 层数据拆分实现，适用于 Atlas A2 / Atlas A3 平台。

适用算子　Dispatch GMM Dequant SwiGLU　·　模型类型　MoE

**继承关系** 以 `AtlasCommRemoteChunkCopy` 为策略的 [`CommBlock`](comm_block.md) 偏特化。`Params` 是 `ParamsBase<IsDynamic>` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlock`](#commblock) | 按拆分位置在同一 UB 槽中定位数据和缩放因子。 |
| [`InitBlockLoop`](#initblockloop) | 开始分块循环前初始化搬运所需的同步事件。 |
| [`FinalizeBlockLoop`](#finalizeblockloop) | 块循环结束后收尾，保证后续操作可复用核内资源。 |
| [`CommBlock::operator()`](#commblockoperator) | 从一个输入块拷贝出两路目标数据。 |

## 模板参数

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class Dst0Type_, class Dst1Type_,
    class BlockShape_, class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommRemoteChunkCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, Dst0Type_, Dst1Type_, BlockShape_,
    TileRemoteCopy_, TileSwizzle_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L29)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag_` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `Dst0Type_` | `class` | 第一路输出的元素类型和矩阵布局。 |
| `Dst1Type_` | `class` | 第二路输出的元素类型和向量布局。 |
| `BlockShape_` | `class` | 通信块的静态行列数。 |
| `TileRemoteCopy_` | `class` | 单个 Tile 的远端读写实现，决定搬运方向。 |
| `TileSwizzle_` | `class` | 块内 Tile 的遍历顺序。 |

## 运行参数

### [`ParamsBase<false>`](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L65)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `chunkByteOffset` | `uint32_t` | 输入每行内第二路数据的起始字节偏移，也是第一路数据的字节数。 |

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L78)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `tileParams` | `TileParams` | Tile 层运行参数，包括动态有效形状等。 |
| `chunkByteOffset` | `uint32_t` | 输入每行内第二路数据的起始字节偏移，也是第一路数据的字节数。 |

## 接口说明

### `CommBlock`

**源码** [`comm_block_remote_chunk_copy.hpp` L100](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L100) · `Catccos::Comm::Block`

### 功能说明

按拆分位置在同一 UB 槽中定位数据和缩放因子。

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

`chunkByteOffset` 按字节指定第二路数据的起点，须与每行打包方式一致。

### 调用示例

```cpp
// 为 Token 数据和逐行缩放因子配置两个输出。
RemoteCommBlock blockCopy(resource, remoteCommParams);
```

### `InitBlockLoop`

**源码** [`comm_block_remote_chunk_copy.hpp` L112](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L112) · `Catccos::Comm::Block`

### 功能说明

开始分块循环前初始化搬运所需的同步事件。

### 函数原型

```cpp
void InitBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

进入本核的分块循环前调用一次，配对使用 `FinalizeBlockLoop`。

### 调用示例

```cpp
// 在本核首次使用 UB 槽之前设置流水事件。
blockCopy.InitBlockLoop();
```

### `FinalizeBlockLoop`

**源码** [`comm_block_remote_chunk_copy.hpp` L122](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L122) · `Catccos::Comm::Block`

### 功能说明

块循环结束后收尾，保证后续操作可复用核内资源。

### 函数原型

```cpp
void FinalizeBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

须在 `InitBlockLoop` 之后调用。该操作只收尾本核的搬运流水，跨卡同步仍由调用方安排。

### 调用示例

```cpp
// 处理完末块后，等本核的 UB 槽全部可复用。
blockCopy.FinalizeBlockLoop();
```

### `CommBlock::operator()`

**源码** [`comm_block_remote_chunk_copy.hpp` L134](../../../../../include/catccos/comm/block/comm_block_remote_chunk_copy.hpp#L134) · `Catccos::Comm::Block`

### 功能说明

从一个输入块拷贝出两路目标数据。

### 函数原型

```cpp
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst0> const& gmDst0, LayoutDst0 const& layoutDst0,
    AscendC::GlobalTensor<ElementDst1> const& gmDst1, LayoutDst1 const& layoutDst1,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | 已定位的源数据块起点。每行依次存放两路数据。 |
| `layoutSrc` | `LayoutSrc const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmDst0` | `AscendC::GlobalTensor<ElementDst0> const&` | 第一路输出矩阵的写入位置。 |
| `layoutDst0` | `LayoutDst0 const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmDst1` | `AscendC::GlobalTensor<ElementDst1> const&` | 第二路输出向量的写入位置，每个输入行对应一个元素。 |
| `layoutDst1` | `LayoutDst1 const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `actualCommBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `rankIdx` | `uint32_t` | 为兼容通信块接口保留。当前实现直接读取 `gmSrc`，不会用卡号换算源地址。 |

### 约束说明

源为已打包的行，目标分别为矩阵与向量。两路输出须能容纳本次有效行数。

### 调用示例

```cpp
// 从对端读一次，拆分得到量化矩阵和每个 Token 的缩放因子。
blockCopy(gmSrc, layoutSrc, gmDst0, layoutDst0, gmDst1, layoutDst1, actualCommBlockShape, rankIdx);
```

引用此文件　[通信块模板入口](comm_block.md)
