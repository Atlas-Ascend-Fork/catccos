# CommBlock （分层搬运）

[English](../../../../en/api/comm/block/comm_block_hierarchical_copy.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，根据链路选择 MTE 分块搬运或 UDMA、RDMA 多队列传输。

适用算子　QuantMatmul AllToAll、分层 AllToAll　·　模型类型　通用

源、目标均须为行主序，元素类型相同且占用完整字节。地址已含外层轮次偏移。MTE 按 Tile 搬运，网络路径根据行步长选择连续搬运或分行提交。单条网络请求在本实现中最多 256 MiB。UDMA 返回后须在复用源槽或消费 GET 结果前等待相关 QP。RDMA 选择 `Deferred` 时，调用方还须保持源地址有效并调用 `QuietRdma`。

**继承关系** 以 `AtlasCommHierarchicalCopy` 为策略的 [`CommBlock`](comm_block.md) 偏特化。`Params` 是 `ParamsBase<IsDynamic>` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlock`](#commblock) | 为每个 UB 缓冲槽分配 32 KiB 和一个事件编号。 |
| [`CommBlock::operator()`](#commblockoperator) | 提交一个块。返回 true 表示有网络请求提交，MTE 搬运和空块返回 false。 |
| [`QuietRdma`](#quietrdma) | 等待指定对端各 RDMA 队列的在途请求完成，再复用发送区。 |

## 模板参数

```cpp
template <
    class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_, class SrcType_, class DstType_, class BlockShape_,
    class TileRemoteCopy_, class TileSwizzle_>
class CommBlock<
    AtlasCommHierarchicalCopy<ArchTag_, UB_STAGES_, IsDynamic_>, SrcType_, DstType_, BlockShape_, TileRemoteCopy_,
    TileSwizzle_>;
```

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L34)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag_` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲槽数，取 1 至 8。每槽占 32 KiB，合计须在架构的 UB 容量以内。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `DstType_` | `class` | 目标张量类型，描述元素与布局。 |
| `BlockShape_` | `class` | 通信块的静态行列数。 |
| `TileRemoteCopy_` | `class` | 单个 Tile 的远端读写实现，决定搬运方向。 |
| `TileSwizzle_` | `class` | 块内 Tile 的遍历顺序。 |

## 运行参数

### [`ParamsBase<true>`](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L87)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |

## 接口说明

### `CommBlock`

**源码** [`comm_block_hierarchical_copy.hpp` L103](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L103) · `Catccos::Comm::Block`

### 功能说明

为每个 UB 缓冲槽分配 32 KiB 和一个事件编号。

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

使用相同元素类型和行主序布局。UB 缓冲槽为 1 至 8 个，每个 32 KiB，合计不得超出本核 UB 容量。

### 调用示例

```cpp
// QuantMatmul AllToAll 为当前核配置分层搬运。
BlockComm blockCopy(resource, params);
```

### `CommBlock::operator()`

**源码** [`comm_block_hierarchical_copy.hpp` L120](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L120) · `Catccos::Comm::Block`

### 功能说明

提交一个块。返回 true 表示有网络请求提交，MTE 搬运和空块返回 false。

### 函数原型

```cpp
bool operator()(
    AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
    AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
    MatrixCoord const& actualCommBlockShape, uint32_t rankIdx, CopyTransport transport, uint32_t qpNum = 1,
    RdmaCompletion rdmaCompletion = RdmaCompletion::Wait);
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
| `transport` | `CopyTransport` | 访问当前对端使用的链路，取 Mte、Udma 或 Rdma。 |
| `qpNum` | `uint32_t = 1` | 本次使用的队列对数，取 1 至 4，且不得超过该对端已分配的数量。 |
| `rdmaCompletion` | `RdmaCompletion = RdmaCompletion::Wait` | Wait 在本次搬运内等待，Deferred 由上层稍后调用 QuietRdma。 |

### 约束说明

网络链路的 `qpNum` 须为 1 至 4，且不超过已配置数量。复用缓冲或消费 Get 结果前须等 UDMA 请求完成，延迟完成的 RDMA 同样要等待。

### 调用示例

```cpp
// 默认等待 RDMA 搬运完成。源、目标已加上本轮窗口偏移。
bool submitted = blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape,
                           rankIdx, Catccos::detail::CopyTransport::Rdma, qpNum);
```

### `QuietRdma`

**源码** [`comm_block_hierarchical_copy.hpp` L156](../../../../../include/catccos/comm/block/comm_block_hierarchical_copy.hpp#L156) · `Catccos::Comm::Block`

### 功能说明

等待指定对端各 RDMA 队列的在途请求完成，再复用发送区。

### 函数原型

```cpp
void QuietRdma(uint32_t rankIdx, uint32_t qpNum = 1);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rankIdx` | `uint32_t` | 本次通信访问的对端卡号。 |
| `qpNum` | `uint32_t = 1` | 本次使用的队列对数，取 1 至 4，且不得超过该对端已分配的数量。 |

### 约束说明

只用于启用 RDMA 的构建，必须覆盖该对端本批提交的全部 QP。在等待结束前保留源数据。

### 调用示例

```cpp
// 选择 Deferred 时，在下一轮覆盖发送区前等待该对端的 RDMA 请求。
blockCopy.QuietRdma(rankIdx, qpNum);
```

## 样例与源码

- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README.md) · [`ascend950_quant_matmul_alltoall_device.h`](../../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h)
