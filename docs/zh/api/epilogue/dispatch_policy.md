# 后处理调度策略（Epilogue Dispatch Policies）

[English](../../../en/api/epilogue/dispatch_policy.md)

> [代码位置](../../../../include/catccos/epilogue/dispatch_policy.hpp) · [Block 接口](block/README.md) · [CATCCOS API 列表](../README.md)

## 概述

选择量化、反量化和 SwiGLU 等后处理实现。

适用算子　Quant AllGather、专家矩阵乘　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`EpilogueAtlasA2PerTokenDequantSwiglu`](#epilogueatlasa2pertokendequantswiglu) | 为 Atlas A2 选择 SwiGLU 激活，支持先按 Token 反量化。 |
| [`EpilogueAscend950RegBaseSwiglu`](#epilogueascend950regbaseswiglu) | 配置 Ascend 950 上以寄存器为基础的 SwiGLU 计算分块。 |
| [`EpilogueAtlasA5PerTensorQuant`](#epilogueatlasa5pertensorquant) | 为 Ascend 950 选择整张量共享缩放因子的量化策略。 |
| [`EpilogueAtlasA2PerTokenDequantWithDst`](#epilogueatlasa2pertokendequantwithdst) | 为 Atlas A2 选择带目标输出的逐 Token 反量化策略。 |

## `EpilogueAtlasA2PerTokenDequantSwiglu`

**源码** [`dispatch_policy.hpp` L19](../../../../include/catccos/epilogue/dispatch_policy.hpp#L19) · 策略结构体 · `Catccos::Epilogue`

### 功能说明

为 Atlas A2 选择 SwiGLU 激活，支持先按 Token 反量化。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequantSwiglu {
    using ArchTag = Catlass::Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 缓冲级数。对应的 SwiGLU 实现最多支持 2 级。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::AtlasA2` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES

### 约束说明

反量化结果须能分为长度相同的门控和数值分支。

### 调用示例

```cpp
// 在专家计算后按 Token 反量化并激活。
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<2>;
```

## `EpilogueAscend950RegBaseSwiglu`

**源码** [`dispatch_policy.hpp` L25](../../../../include/catccos/epilogue/dispatch_policy.hpp#L25) · 策略结构体 · `Catccos::Epilogue`

### 功能说明

配置 Ascend 950 上以寄存器为基础的 SwiGLU 计算分块。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, uint32_t TILE_M_ = 1>
struct EpilogueAscend950RegBaseSwiglu {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t TILE_M = TILE_M_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 缓冲级数。寄存器级 SwiGLU 支持 1 级或 2 级。 |
| `TILE_M_` | `uint32_t，默认 1` | 每个 Tile 的行数，须大于 0。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |
| `TILE_M` | `TILE_M_` | 指定每块处理的行数。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES、TILE_M

### 约束说明

`TILE_M_` 须为正，缓冲区须容纳当前行块的两路输入。

### 调用示例

```cpp
// 为专家激活配置每次处理的行数。
using Policy = Catccos::Epilogue::EpilogueAscend950RegBaseSwiglu<2, 1>;
```

## `EpilogueAtlasA5PerTensorQuant`

**源码** [`dispatch_policy.hpp` L32](../../../../include/catccos/epilogue/dispatch_policy.hpp#L32) · 策略结构体 · `Catccos::Epilogue`

### 功能说明

为 Ascend 950 选择整张量共享缩放因子的量化策略。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_, bool IsDynamic_ = false>
struct EpilogueAtlasA5PerTensorQuant {
    using ArchTag = Catlass::Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool IsDynamic = IsDynamic_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中交替使用的缓冲级数。所需空间由每级占用量和级数共同决定。 |
| `IsDynamic_` | `bool = false` | 量化策略的编译期标记。当前量化实现始终由 `actualBlockShape` 指定处理长度。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `ArchTag` | `Catlass::Arch::Ascend950` | 选择对应架构的实现。 |
| `UB_STAGES` | `UB_STAGES_` | 指定 UB 的缓冲级数。 |
| `IsDynamic` | `IsDynamic_` | 保存模板参数 `IsDynamic_` 的值。 |

### 输出 生成编译期策略类型，向使用方提供 ArchTag、UB_STAGES、IsDynamic

### 约束说明

同一张量各元素使用同一个缩放值。

### 调用示例

**Quant AllGather** · AIV 在聚集之前量化本卡输入

对输入各块复用同一个缩放因子。量化结果作为后续跨卡搬运的输入，通信块按量化后的类型解释数据。

```cpp
// 采用两级 UB 缓冲，实际块大小在运行时给出。
using Policy = Catccos::Epilogue::EpilogueAtlasA5PerTensorQuant<2, true>;
using BlockQuant = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, InputType, OutputType, ElementScale, TileSchedulerForQuant>;

// 量化后再通信，发送块和接收块都使用量化后的数据类型。
using RemoteSrcType = OutputType;
using RemoteDstType = OutputType;
```

**源码位置** [量化块配置 L86](../../../../examples/ascend950_quant_allgather/quant_allgather_device.h#L86) · [量化调用 L218](../../../../include/catccos/comm/kernel/quant_allgather.hpp#L218)

## `EpilogueAtlasA2PerTokenDequantWithDst`

**源码** [`dispatch_policy.hpp` L39](../../../../include/catccos/epilogue/dispatch_policy.hpp#L39) · 策略结构体 · `Catccos::Epilogue`

### 功能说明

为 Atlas A2 选择带目标输出的逐 Token 反量化策略。

**继承关系** 策略模板，无显式基类。

### 函数原型

```cpp
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequantWithDst {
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

按有效行数准备逐 Token 缩放因子并分配目标内存。

### 调用示例

```cpp
// 将逐 Token 反量化结果写入目标张量。
using Policy = Catccos::Epilogue::EpilogueAtlasA2PerTokenDequantWithDst<2>;
```

## 样例与源码

- [`matmul_dequant_reduce_scatter_write`](../../../../examples/matmul_dequant_reduce_scatter_write/README.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)
