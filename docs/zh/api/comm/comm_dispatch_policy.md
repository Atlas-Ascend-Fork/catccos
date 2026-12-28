# 通信调度策略（Comm Dispatch Policies）

[English](../../../en/api/comm/comm_dispatch_policy.md)

> [代码位置](../../../../include/catccos/comm/comm_dispatch_policy.hpp) · [Block 接口](block/README.md) · [CATCCOS API 列表](../README.md)

## 概述

选择搬运方式、UB 缓冲级数和形状配置。

适用算子　AllGather MatMul、QuantMatmul AllToAll 等　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`AtlasA2CommToShareMem`](#atlasa2commtosharemem) | 为 Atlas A2 选择从共享内存到共享内存的搬运策略。 |
| [`AtlasA2CommToLocalMem`](#atlasa2commtolocalmem) | 为 Atlas A2 选择从共享内存读入本地内存的搬运策略。 |
| [`AtlasCommRemoteCopy`](#atlascommremotecopy) | 按给定芯片架构和 UB 缓冲级数配置远端数据搬运。 |
| [`AtlasCommUdmaRemoteCopy`](#atlascommudmaremotecopy) | 选择 UDMA 远端搬运，并指定片上缓冲级数。 |
| [`AtlasCommHierarchicalCopy`](#atlascommhierarchicalcopy) | 为分层通信选择搬运策略，供通信块执行 MTE、UDMA 或 RDMA。 |
| [`AtlasCommRemoteChunkCopy`](#atlascommremotechunkcopy) | 按 Chunk 分段处理远端数据，配置每段搬运所用的 UB 流水。 |
| [`AtlasCommLocalCopy`](#atlascommlocalcopy) | 配置本卡数据拷贝，可选择静态或动态分块。 |
| [`AtlasA2CommLocalCopy`](#atlasa2commlocalcopy) | 使用 Atlas A2 的本地拷贝策略，省去显式架构参数。 |
| [`AtlasA2PerTensorDequant`](#atlasa2pertensordequant) | 为 Atlas A2 配置反量化策略。[对应的 Block 实现](block/block_per_tensor_dequant.md)按列读取缩放向量。 |
| [`AtlasA2CommRdmaCopy`](#atlasa2commrdmacopy) | 为 Atlas A2 选择 RDMA 通信块的拷贝策略。 |
| [`AtlasA5CommLocalCast`](#atlasa5commlocalcast) | 为 Ascend 950 配置本地数据类型转换。 |
| [`EpilogueAscend950DynamicMxQuant`](#epilogueascend950dynamicmxquant) | 为 Ascend 950 配置 MX 动态量化的分组大小和舍入模式。 |

## `AtlasA2CommToShareMem`

**源码** [`comm_dispatch_policy.hpp` L22](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L22) · 策略结构体 · `Catccos::Comm`

### 功能说明

为 Atlas A2 选择从共享内存到共享内存的搬运策略。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA2CommToShareMem {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 区分动态与静态配置的模板标记。该结构体没有单独定义 IsDynamic 成员。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

目标须落在已分配的共享区内。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 将本卡结果写入共享区。
using Policy = Catccos::Comm::AtlasA2CommToShareMem<2>;
```

## `AtlasA2CommToLocalMem`

**源码** [`comm_dispatch_policy.hpp` L29](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L29) · 策略结构体 · `Catccos::Comm`

### 功能说明

为 Atlas A2 选择从共享内存读入本地内存的搬运策略。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA2CommToLocalMem {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 区分动态与静态配置的模板标记。该结构体没有单独定义 IsDynamic 成员。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

在生产者完成写入后再读取对应区域。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 将共享区中的结果读入本地。
using Policy = Catccos::Comm::AtlasA2CommToLocalMem<2>;
```

## `AtlasCommRemoteCopy`

**源码** [`comm_dispatch_policy.hpp` L35](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L35) · 策略结构体 · `Catccos::Comm`

### 功能说明

按给定芯片架构和 UB 缓冲级数配置远端数据搬运。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommRemoteCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ArchTag_` | `class` | 目标芯片的架构类型，传给下层组件作为 ArchTag。 |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 区分动态与静态配置的模板标记。该结构体没有单独定义 IsDynamic 成员。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

Tile 的传输方向和链路须与搬运任务一致。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

**AllGather MatMul** · 编译期配置搬运 A 的通信块

通信策略决定架构和 UB 缓冲级数。传给 CommBlock 的 TileRemoteCopy 再决定怎样把 A 的分片写到对端。

```cpp
// 沿用 AllGatherMatmulConfig 的架构标签、缓冲级数和动态形状开关。
using CommDispatchPolicy =
    Catccos::Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;

// 组合通信策略、源和目标类型、Tile 搬运与遍历方式。
using BlockComm = Catccos::Comm::Block::CommBlock<
    CommDispatchPolicy, RemoteSrcType, RemoteDstType, void, TileRemoteCopy, TileScheduler>;
```

**源码位置** [通信块配置 L78](../../../../examples/allgather_matmul/allgather_matmul_device.h#L78)

**相关接口** [`TileRemoteCopy`](../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29)、[`CopyDirect`](../../../../include/catccos/detail/remote_copy_type.hpp#L17)

## `AtlasCommUdmaRemoteCopy`

**源码** [`comm_dispatch_policy.hpp` L41](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L41) · 策略结构体 · `Catccos::Comm`

### 功能说明

选择 UDMA 远端搬运，并指定片上缓冲级数。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <class ArchTag_, uint32_t UB_STAGES_>
struct AtlasCommUdmaRemoteCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ArchTag_` | `class` | 目标芯片的架构类型，传给下层组件作为 ArchTag。 |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

对端必须能通过已初始化的 UDMA 链路访问。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 给同组目标配置 UDMA 搬运。
using Policy = Catccos::Comm::AtlasCommUdmaRemoteCopy<Catlass::Arch::Ascend950, 1>;
```

## `AtlasCommHierarchicalCopy`

**源码** [`comm_dispatch_policy.hpp` L47](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L47) · 策略结构体 · `Catccos::Comm`

### 功能说明

为分层通信选择搬运策略，供通信块执行 MTE、UDMA 或 RDMA。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommHierarchicalCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ArchTag_` | `class` | 目标芯片的架构类型，传给下层组件作为 ArchTag。 |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 区分动态与静态配置的模板标记。该结构体没有单独定义 IsDynamic 成员。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

分组大小须与实际可达的 UDMA 域一致。

该类型为通信块提供策略。实际目标卡由调度器选择，通信块根据本次传入的方式执行搬运。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

**HierarchicalCommSwizzle · 一核对应一张卡**

以独立分层 AllToAll 为例，本卡是卡 0，分组大小为 2。每张卡有 384 行要搬，COMM_BLOCK_M = 128。列方向始终完整，向下看同一核的轮次。

目标卡 0 使用 MTE，目标卡 1 使用 UDMA，目标卡 2 和 3 使用 RDMA。

本卡分 3 次，每次 128 行。其余卡各调度 1 块，覆盖当前窗口全部行。这里的 1 块是调度单位，底层仍可按队列或报文限制拆分。QuantMatmul AllToAll 的本卡结果由 AIC 直写。

[选择传输方式 L49](../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L49) · [分块坐标 L104](../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L104)

**QuantMatmul AllToAll** · 为矩阵乘结果配置分层发送

AIC 生成目标卡需要的列块后，AIV 等该目标的数据就绪，再用通信块发送。同组对端用 UDMA，跨组用 RDMA，本卡结果由 AIC 直接写入输出。

```cpp
// 1 表示通信块使用一级 UB 缓冲，true 表示运行时传入分块形状。
using CommDispatch = Catccos::Comm::AtlasCommHierarchicalCopy<ArchTag, 1, true>;
using BlockComm = Catccos::Comm::Block::CommBlock<
    CommDispatch, ByteType, ByteType, void, TileComm, TileSwizzle>;

// 单独配置调度器。它根据本卡和目标卡所属的组选择链路。
using CommScheduler = Catccos::Comm::Block::HierarchicalCommSwizzle<
    CORE_COUNT, GROUP_SIZE, COMM_BLOCK_M>;
```

**源码位置** [算子配置 L76](../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h#L76) · [发送当前窗口 L694](../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L694)

**相关接口** [`HierarchicalAllToAll`](../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L32)、[`CopyTransport`](../../../../include/catccos/detail/remote_copy_type.hpp#L18)

## `AtlasCommRemoteChunkCopy`

**源码** [`comm_dispatch_policy.hpp` L53](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L53) · 策略结构体 · `Catccos::Comm`

### 功能说明

按 Chunk 分段处理远端数据，配置每段搬运所用的 UB 流水。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommRemoteChunkCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ArchTag_` | `class` | 目标芯片的架构类型，传给下层组件作为 ArchTag。 |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 区分动态与静态配置的模板标记。该结构体没有单独定义 IsDynamic 成员。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

拆分位置和两个输出布局须匹配分片大小。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 在专家分发中拆分通信块。
using Policy = Catccos::Comm::AtlasCommRemoteChunkCopy<ArchTag, 2, true>;
```

## `AtlasCommLocalCopy`

**源码** [`comm_dispatch_policy.hpp` L59](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L59) · 策略结构体 · `Catccos::Comm`

### 功能说明

配置本卡数据拷贝，可选择静态或动态分块。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <class ArchTag_, uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasCommLocalCopy {
    using ArchTag = ArchTag_;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IsDynamic = IsDynamic_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ArchTag_` | `class` | 目标芯片的架构类型，传给下层组件作为 ArchTag。 |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | true 表示使用运行时形状配置，false 表示选择静态配置。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `ArchTag_` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |
| `IsDynamic` | `IsDynamic_` | 指示下层是否使用动态配置。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES、IsDynamic

### 约束说明

源和目标均须位于当前卡可访问的内存中。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 在本卡的两个区域间分块搬运。
using Policy = Catccos::Comm::AtlasCommLocalCopy<ArchTag, 2>;
```

**相关接口** [`AtlasA2CommLocalCopy`](#atlasa2commlocalcopy)

## `AtlasA2CommLocalCopy`

**源码** [`comm_dispatch_policy.hpp` L66](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L66) · 类型别名 · `Catccos::Comm`

### 功能说明

使用 Atlas A2 的本地拷贝策略，省去显式架构参数。

别名模板，将 `AtlasCommLocalCopy` 的架构参数固定为 `Catlass::Arch::AtlasA2`。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
using AtlasA2CommLocalCopy =
    AtlasCommLocalCopy<Catlass::Arch::AtlasA2, UB_STAGES_, IsDynamic_>;
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | true 表示使用运行时形状配置，false 表示选择静态配置。 |

### 输出 得到 `AtlasCommLocalCopy<Catlass::Arch::AtlasA2, UB_STAGES_, IsDynamic_>` 类型

### 约束说明

架构已固定为 Atlas A2，填写缓冲级数和可选的动态开关即可。

### 调用示例

```cpp
// 为 Atlas A2 复用本卡搬运模板。
using Policy = Catccos::Comm::AtlasA2CommLocalCopy<2>;
```

**相关接口** [`AtlasCommLocalCopy`](#atlascommlocalcopy)

## `AtlasA2PerTensorDequant`

**源码** [`comm_dispatch_policy.hpp` L70](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L70) · 策略结构体 · `Catccos::Comm`

### 功能说明

为 Atlas A2 配置反量化策略。[对应的 Block 实现](block/block_per_tensor_dequant.md)按列读取缩放向量。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA2PerTensorDequant {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IsDynamic = IsDynamic_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | true 表示使用运行时形状配置，false 表示选择静态配置。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |
| `IsDynamic` | `IsDynamic_` | 指示下层是否使用动态配置。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES、IsDynamic

### 约束说明

与按列读取缩放因子的搬运块配套使用，缩放向量须覆盖有效列。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 为计算结果配置反量化。
using Policy = Catccos::Comm::AtlasA2PerTensorDequant<2>;
```

## `AtlasA2CommRdmaCopy`

**源码** [`comm_dispatch_policy.hpp` L77](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L77) · 策略结构体 · `Catccos::Comm`

### 功能说明

为 Atlas A2 选择 RDMA 通信块的拷贝策略。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_>
struct AtlasA2CommRdmaCopy {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

初始化 RDMA 并完成通信区注册后再使用对应搬运块。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 在跨卡聚集时选择 RDMA 写。
using Policy = Catccos::Comm::AtlasA2CommRdmaCopy<2>;
```

## `AtlasA5CommLocalCast`

**源码** [`comm_dispatch_policy.hpp` L83](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L83) · 策略结构体 · `Catccos::Comm`

### 功能说明

为 Ascend 950 配置本地数据类型转换。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct AtlasA5CommLocalCast {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 区分动态与静态配置的模板标记。该结构体没有单独定义 IsDynamic 成员。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

源和目的元素类型须有对应的转换实现。

`UB_STAGES_` 须与搬运块的 UB 分配相匹配。

### 调用示例

```cpp
// 在本地搬运时转换元素类型。
using Policy = Catccos::Comm::AtlasA5CommLocalCast<2>;
```

## `EpilogueAscend950DynamicMxQuant`

**源码** [`comm_dispatch_policy.hpp` L89](../../../../include/catccos/comm/comm_dispatch_policy.hpp#L89) · 策略结构体 · `Catccos::Comm`

### 功能说明

为 Ascend 950 配置 MX 动态量化的分组大小和舍入模式。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, uint32_t BLOCK_SIZE_ = 32, int64_t ROUND_MODE_ = 4>
struct EpilogueAscend950DynamicMxQuant {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t BLOCK_SIZE = BLOCK_SIZE_;
    static constexpr int64_t ROUND_MODE = ROUND_MODE_; // 4=rint, 1=floor, 0=round
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `BLOCK_SIZE_` | `uint32_t，默认 32` | 每组参与 MX 量化的元素个数。 |
| `ROUND_MODE_` | `int64_t，默认 4` | 量化时使用的舍入模式。4 对应 rint，1 对应 floor，0 对应 round。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |
| `BLOCK_SIZE` | `BLOCK_SIZE_` | 设置 MX 量化分组大小。 |
| `ROUND_MODE` | `ROUND_MODE_` | 传递舍入模式。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES、BLOCK_SIZE、ROUND_MODE

### 约束说明

分组长度和舍入模式须与量化实现、Scale 布局匹配。

### 调用示例

```cpp
// 按每组 32 个值生成 MX 缩放因子。
using Policy = Catccos::Comm::EpilogueAscend950DynamicMxQuant<2, 32, 4>;
```

## 样例与源码

- [`allgather_matmul`](../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../../operators.md)。
