# CommBlock （本地搬运）

[English](../../../../en/api/comm/block/comm_block_local_copy.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，通过 UB 分块搬运本卡数据。

适用算子　AllToAllV GMM、Dispatch FFN Combine　·　模型类型　MoE

**继承关系** 以 `AtlasCommLocalCopy` 为策略的 [`CommBlock`](comm_block.md) 偏特化。`Params` 是 `ParamsBase<IsDynamic>` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlock`](#commblock) | 按 Tile 大小在本核 UB 中划分本地搬运缓冲槽。 |
| [`InitBlockLoop`](#initblockloop) | 开始分块循环前初始化搬运所需的同步事件。 |
| [`FinalizeBlockLoop`](#finalizeblockloop) | 块循环结束后收尾，保证后续操作可复用核内资源。 |
| [`CommBlock::operator()`](#commblockoperator) | 在本卡上按 Tile 拆分和搬运一个矩阵块。 |

## 模板参数

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_,
    class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommLocalCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_,
    TileSwizzle_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L32)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag_` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `DstType_` | `class` | 目标张量类型，描述元素与布局。 |
| `BlockShape_` | `class` | 通信块的静态行列数。 |
| `TileRemoteCopy_` | `class` | 提供 Tile 形状及运行参数。实际数据由本地 GM 到 UB、UB 到 GM 两次搬运完成。 |
| `TileSwizzle_` | `class` | 块内 Tile 的遍历顺序。 |

## 运行参数

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L72)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `tileParams` | `TileParams` | Tile 层运行参数，包括动态有效形状等。 |

## 接口说明

### `CommBlock`

**源码** [`comm_block_local_copy.hpp` L93](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L93) · `Catccos::Comm::Block`

### 功能说明

按 Tile 大小在本核 UB 中划分本地搬运缓冲槽。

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

本卡 GM 与 UB 之间搬运。Tile 在 UB 中对齐后的大小须能放入单个缓冲槽。

### 调用示例

```cpp
// 为本卡矩阵搬运准备 UB 缓冲区。
LocalCommBlock blockCopy(resource, params);
```

### `InitBlockLoop`

**源码** [`comm_block_local_copy.hpp` L108](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L108) · `Catccos::Comm::Block`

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

**源码** [`comm_block_local_copy.hpp` L117](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L117) · `Catccos::Comm::Block`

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

**源码** [`comm_block_local_copy.hpp` L128](../../../../../include/catccos/comm/block/comm_block_local_copy.hpp#L128) · `Catccos::Comm::Block`

### 功能说明

在本卡上按 Tile 拆分和搬运一个矩阵块。

### 函数原型

```cpp
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst, MatrixCoord const& actualBlockShape);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入张量在当前块的起点。 |
| `layoutSrc` | `LayoutSrc const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | 输出张量在当前块的起点。 |
| `layoutDst` | `LayoutDst const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `actualBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |

### 约束说明

传入本卡的源和目标视图，边界块按实际行列裁剪。先初始化流水事件。

### 调用示例

```cpp
// 处理本地专家的连续输入块。
blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualBlockShape);
```

## 样例与源码

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h)
- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h)
- [`dispatch_gmm`](../../../../../examples/dispatch_gmm/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm/alltoallv_gmm_v2_device.h)
- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h)
