# MmadAtlasA2PingpongOptionalBias

[English](../../../en/api/dgemm/dispatch_policy.md)

> [代码位置](../../../../include/catccos/dgemm/dispatch_policy.hpp) · [Block 接口](block/README.md) · [CATCCOS API 列表](../README.md)

## 概述

配置 Atlas A2 平台的双缓冲矩阵乘和 Unit Flag。

适用算子　MatMul Dequant ReduceScatter　·　模型类型　Dense

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`MmadAtlasA2PingpongOptionalBias`](#mmadatlasa2pingpongoptionalbias) | 为 Atlas A2 选择支持可选偏置的双缓冲矩阵乘策略。 |

## `MmadAtlasA2PingpongOptionalBias`

**源码** [`dispatch_policy.hpp` L23](../../../../include/catccos/dgemm/dispatch_policy.hpp#L23) · 策略结构体 · `Catccos::Gemm`

### 功能说明

为 Atlas A2 选择支持可选偏置的双缓冲矩阵乘策略。

**继承关系** 公开继承 `Catlass::Gemm::MmadAtlasA2`，在基类上配置双缓冲和 Unit Flag。

### 函数原型

```cpp
template <bool ENABLE_UNIT_FLAG_ = false>
struct MmadAtlasA2PingpongOptionalBias : public Catlass::Gemm::MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ENABLE_UNIT_FLAG_` | `bool = false` | 是否启用矩阵乘单元的 Unit Flag 标记。该开关控制同步标记，偏置由计算块的调用方式决定。 |

**类型与常量**

| 成员 | 取值 | 用途 |
| --- | --- | --- |
| `STAGES` | `2` | 固定使用两级缓冲。 |
| `ENABLE_UNIT_FLAG` | `ENABLE_UNIT_FLAG_` | 传递 Unit Flag 开关。 |

### 输出 生成编译期策略类型，向使用方提供 STAGES、ENABLE_UNIT_FLAG

### 约束说明

仅用于匹配此策略的 Atlas A2 计算块。`ENABLE_UNIT_FLAG_` 控制同步，与偏置地址是否有效相互独立。

### 调用示例

**MatMul Dequant ReduceScatter** · 为 AIC 配置支持可选偏置的矩阵乘

AIC 根据偏置地址是否有效决定是否使用偏置，先把结果写入临时区，供 AIV 反量化和归约。

```cpp
// false 控制 Unit Flag。是否使用偏置由运行时的偏置地址决定。
using Policy = Catccos::Gemm::MmadAtlasA2PingpongOptionalBias<false>;
// 为矩阵乘块传入双缓冲策略、两级分块形状和各张量类型。
using BlockMmad = Catlass::Gemm::Block::BlockMmad<
    Policy, L1TileShape, L0TileShape, AType, BType, CType, BiasType>;
```

**源码位置** [矩阵乘配置 L54](../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L54) · [偏置与结果地址 L265](../../../../include/catccos/dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp#L265)

## 样例与源码

- [`matmul_dequant_reduce_scatter_write`](../../../../examples/matmul_dequant_reduce_scatter_write/README.md) · [`matmul_dequant_reduce_scatter_write_device.h`](../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h)
