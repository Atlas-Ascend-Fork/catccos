# CommBlock （远端搬运）

[English](../../../../en/api/comm/block/comm_block_remote_copy.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，按 Tile 调度本卡与对端之间的数据搬运。

适用算子　AllGather MatMul、Quant AllGather　·　模型类型　通用

二维 MTE 特化按布局切 Tile，一维特化用 MTE Get 从对端读入连续元素。两种特化在循环前后分别调用 `InitBlockLoop()` 和 `FinalizeBlockLoop()`。

[UDMA 特化](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L307) 采用二维接口，由传入的 Tile 提交网络请求。该特化无上述循环接口，调用方需在复用 GM 数据或读取结果前等待请求完成。

**继承关系** `CommBlock` 的三个偏特化分别处理二维 MTE、一维 MTE 和 UDMA。二维 MTE 的 `Params` 是 `ParamsBase<IsDynamic>` 的别名，一维 MTE 单独定义 `Params`，UDMA 构造时只需核内资源。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlock`](#commblock) | 根据选定的链路划分 UB 数据缓冲区或队列提交空间。 |
| [`InitBlockLoop`](#initblockloop) | 开始分块循环前初始化搬运所需的同步事件。 |
| [`FinalizeBlockLoop`](#finalizeblockloop) | 块循环结束后收尾，保证后续操作可复用核内资源。 |
| [`CommBlock::operator()`](#commblockoperator) | 按选定方式在本卡与指定卡之间搬运有效数据。 |

## 模板参数

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_,
    class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_,
    TileSwizzle_>;

template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_>

class CommBlock<AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_>;

template <class ArchTag_, uint32_t UB_STAGES_, class SrcType_, class DstType_, class TileRemoteCopy_>
class CommBlock<AtlasCommUdmaRemoteCopy<ArchTag_, UB_STAGES_>, SrcType_, DstType_, TileRemoteCopy_>;
```

### [`CommBlock · AtlasCommRemoteCopy`（二维）](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L35)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag_` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `DstType_` | `class` | 目标张量类型，描述元素与布局。 |
| `BlockShape_` | `class` | 通信块的静态行列数。 |
| `TileRemoteCopy_` | `class` | 单个 Tile 的远端读写实现，决定搬运方向。 |
| `TileSwizzle_` | `class` | 块内 Tile 的遍历顺序。 |

### [`CommBlock · AtlasCommRemoteCopy`（一维）](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L171)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag_` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `DstType_` | `class` | 目标张量类型，描述元素与布局。 |
| `BlockShape_` | `class` | 通信块的静态行列数。 |

### [`CommBlock · AtlasCommUdmaRemoteCopy`](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L270)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag_` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `DstType_` | `class` | 目标张量类型，描述元素与布局。 |
| `TileRemoteCopy_` | `class` | 单个 Tile 的远端读写实现，决定搬运方向。 |

## 运行参数

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L73)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |
| `tileParams` | `TileParams` | Tile 层运行参数，包括动态有效形状等。 |

### [`Params`](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L192)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShape` | `uint32_t` | 一维特化的保留字段。实际搬运元素数由 `operator()` 的 `actualCommBlockShape` 给出。 |

## 接口说明

### `CommBlock`

**源码** [`comm_block_remote_copy.hpp` L94](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L94) · [L201](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L201) · [L290](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L290) · `Catccos::Comm::Block`

### 功能说明

根据选定的链路划分 UB 数据缓冲区或队列提交空间。

### 函数原型

```cpp
// 二维 MTE
CommBlock(Catlass::Arch::Resource<ArchTag>& resource, Params const& params);

// 一维 MTE
CommBlock(Catlass::Arch::Resource<ArchTag>& resource, Params const&);

// UDMA
CommBlock(Catlass::Arch::Resource<ArchTag>& resource);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `params` | `Params const&` | 当前特化的配置，字段见本页的运行参数。 |
| （未使用） | `Params const&` | 保留的重载参数，函数体未按名称访问它。 |

### 约束说明

二维和一维 MTE 传入各自的 `Params`。UDMA 只传 `resource`，其 UB 空间用于提交请求。

### 调用示例

```cpp
// 分别展示 MTE 和 UDMA 的构造方式，实际按链路选择。
BlockComm blockCopy(resource, params);
UdmaBlockComm udmaCopy(resource);
```

### `InitBlockLoop`

**源码** [`comm_block_remote_copy.hpp` L104](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L104) · [一维 MTE L212](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L212) · `Catccos::Comm::Block`

### 功能说明

开始分块循环前初始化搬运所需的同步事件。

### 函数原型

```cpp
void InitBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

只用于 MTE 特化，首次搬运前初始化所有阶段的事件。

### 调用示例

```cpp
// 在本核首次使用 UB 槽之前设置流水事件。
blockCopy.InitBlockLoop();
```

### `FinalizeBlockLoop`

**源码** [`comm_block_remote_copy.hpp` L114](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L114) · [一维 MTE L222](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L222) · `Catccos::Comm::Block`

### 功能说明

块循环结束后收尾，保证后续操作可复用核内资源。

### 函数原型

```cpp
void FinalizeBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

只用于 MTE 特化，须与 `InitBlockLoop` 配对。UDMA 的完成由调用方单独等待。

### 调用示例

```cpp
// 处理完末块后，等本核的 UB 槽全部可复用。
blockCopy.FinalizeBlockLoop();
```

### `CommBlock::operator()`

**源码** [`comm_block_remote_copy.hpp` L126](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L126) · [L231](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L231) · [UDMA L307](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L307) · `Catccos::Comm::Block`

### 功能说明

按选定方式在本卡与指定卡之间搬运有效数据。

### 函数原型

```cpp
// 二维 MTE、UDMA
void operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);

// 一维 MTE
void operator()(
    AscendC::GlobalTensor<ElementSrc>& gmSrc, AscendC::GlobalTensor<ElementDst>& gmDst,
    uint32_t const& actualCommBlockShape, uint32_t rankIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入张量在当前块的起点。 |
| `layoutSrc` | `LayoutSrc const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | 输出张量在当前块的起点。 |
| `layoutDst` | `LayoutDst const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `actualCommBlockShape` | `MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `rankIdx` | `uint32_t` | 本次通信访问的对端卡号。 |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc>&` | 输入张量在当前块的起点。 |
| `gmDst` | `AscendC::GlobalTensor<ElementDst>&` | 输出张量在当前块的起点。 |
| `actualCommBlockShape` | `uint32_t const&` | 一维连续区内需要搬运的元素数。 |

### 约束说明

一维 MTE 按连续元素个数搬运。二维 MTE 由 Tile 调度分块。UDMA 只提交请求，复用 GM 前须等待完成。

### 调用示例

```cpp
// AllGather 中，将本卡的 A 分片写到指定对端。
blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape, rankIdx);
```

## 样例与源码

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h)
- [`ascend950_mx_quant_allgather`](../../../../../examples/ascend950_mx_quant_allgather/README.md) · [`mx_quant_allgather_device.h`](../../../../../examples/ascend950_mx_quant_allgather/mx_quant_allgather_device.h)
- [`ascend950_quant_allgather`](../../../../../examples/ascend950_quant_allgather/README.md) · [`quant_allgather_device.h`](../../../../../examples/ascend950_quant_allgather/quant_allgather_device.h)
- [`ascend950_quant_alltoall`](../../../../../examples/ascend950_quant_alltoall/README.md) · [`quant_alltoall_device.h`](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h)
