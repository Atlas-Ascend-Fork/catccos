# FixpipeBlockMmad (Async Writeback)

[English](../../../../en/api/dgemm/block/block_mmad_preload_async_fixpipe.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Dispatch GMM Dequant SwiGLU 算子的 Block 层预取和异步写回实现，适用于 Atlas A2 / Atlas A3 平台。

适用算子　Dispatch GMM Dequant SwiGLU　·　模型类型　MoE

**继承关系** `FixpipeBlockMmad` 是结构体模板，无显式基类。此实现提供 `SynchronizeBlock()`，可在切换计算阶段前执行剩余的预取任务。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`SyncFlagFunc`](#syncflagfunc) | 对同一事件编号依次调用 `SetFlag` 和 `WaitFlag`。 |
| [`FixpipeBlockMmad`](#fixpipeblockmmad) | 分配 L1、L0 缓冲区并初始化预取流水事件。 |
| [`FixpipeBlockMmad::operator()`](#fixpipeblockmmadoperator) | 预取 K 分片，队列满时执行最早入队的乘加任务。最后调用 `SynchronizeBlock()` 处理剩余分片。 |
| [`SynchronizeBlock`](#synchronizeblock) | 依次处理预取队列中剩余的 L1 分块，执行乘加并发起结果写回。 |

## 模板参数

### [`FixpipeBlockMmad`](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L37)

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

### `SyncFlagFunc`

**源码** [`block_mmad_preload_async_fixpipe.hpp` L31](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L31)

### 功能说明

对同一事件编号依次调用 `SetFlag` 和 `WaitFlag`。

### 函数原型

```cpp
template <AscendC::HardEvent event>
__aicore__ inline void SyncFlagFunc(int32_t eventID);
```

### 参数说明

`event` 为 `AscendC::HardEvent` 枚举值，指定需要同步的两条流水。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `eventID` | `int32_t` | 核内流水同步使用的事件编号。 |

### 约束说明

`event` 必须匹配发生依赖的两条流水，`eventID` 为本核未冲突的事件编号。

### 调用示例

```cpp
// 在本核上等待矩阵乘流水交还 L0 缓冲区。
Catccos::DGemm::Block::SyncFlagFunc<AscendC::HardEvent::M_MTE1>(eventID);
```

### `FixpipeBlockMmad`

**源码** [`block_mmad_preload_async_fixpipe.hpp` L118](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L118)

### 功能说明

分配 L1、L0 缓冲区并初始化预取流水事件。

### 函数原型

```cpp
CATLASS_DEVICE FixpipeBlockMmad(Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `l1BufAddrStart` | `uint32_t = 0` | 本核 L1 缓冲区起始偏移，以字节为单位。 |

### 约束说明

计算块使用当前核的 `resource`，各级缓冲区须容纳配置的分块和流水级数。

### 调用示例

```cpp
// 在计算循环前，用设备配置选定的 FixpipeBlockMmad 类型初始化核内资源。
BlockMmad blockMmad(resource);
```

### `FixpipeBlockMmad::operator()`

**源码** [`block_mmad_preload_async_fixpipe.hpp` L149](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L149)

### 功能说明

预取 K 分片，队列满时执行最早入队的乘加任务。最后调用 `SynchronizeBlock()` 处理剩余分片。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<uint64_t> const& gmBlockS,
    Catlass::layout::VectorLayout const& layoutScale, GemmCoord const& actualShape,
    Callback&& callback = Callback{});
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
| `gmBlockS` | `AscendC::GlobalTensor<uint64_t> const&` | GM 中逐输出通道的反量化缩放因子。仅在 `ElementA` 为 `int8_t` 时读取。 |
| `layoutScale` | `Catlass::layout::VectorLayout const&` | 缩放向量的布局，当前块按有效输出列数读取。 |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `callback` | `Callback&& = Callback{}` | 随最后一个 K 分片保存，在该块发出写回指令后调用。 |

### 约束说明

回调和输入数据须在预取任务使用期间有效。处理完最后一块后调用 `SynchronizeBlock()`。

### 调用示例

```cpp
// 提交当前块的乘加任务和写回回调。
blockMmad(
    gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, gmBlockS, layoutScale, actualShape,
    callback);
```

### `SynchronizeBlock`

**源码** [`block_mmad_preload_async_fixpipe.hpp` L223](../../../../../include/catccos/dgemm/block/block_mmad_preload_async_fixpipe.hpp#L223)

### 功能说明

依次处理预取队列中剩余的 L1 分块，执行乘加并发起结果写回。

### 函数原型

```cpp
CATLASS_DEVICE void SynchronizeBlock();
```

### 参数说明

无显式参数。

### 约束说明

只处理该对象已预取的剩余任务。跨核消费结果前还需配套的核间同步。

### 调用示例

```cpp
// 最后一个块提交后，执行本对象队列中尚未处理的乘加任务。
blockMmad.SynchronizeBlock();
```

## 样例与源码

- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
