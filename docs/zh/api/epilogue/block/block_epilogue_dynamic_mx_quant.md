# MxQuantTraits 与 MX 动态量化接口

[English](../../../../en/api/epilogue/block/block_epilogue_dynamic_mx_quant.md)

> [代码位置](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

`Catccos::Epilogue::Block::mx_quant_detail` 提供 MX 量化的类型判断、舍入和打包函数。

适用算子　MX Quant AllGather　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`MxQuantTraits`](#mxquanttraits) | 根据输入类型选择计算类型、寄存器宽度和指数位掩码。 |
| [`GetTargetEmaxField`](#gettargetemaxfield) | 返回 FP4 E2M1 的预设指数值，其他类型返回 0。 |
| [`IsFp4Type`](#isfp4type) | 判断 `DstType` 是否为 FP4 类型。 |
| [`IsFp8Type`](#isfp8type) | 判断 `DstType` 是否为 FP8 类型。 |
| [`CalcElementInner`](#calcelementinner) | 在 FP32 寄存器中原位舍入有效元素，保留负零。 |
| [`CalcElementQuant`](#calcelementquant) | 将有效元素乘以缩放因子的倒数，转换到目标格式并打包到字节寄存器。 |

## 模板参数

<a id="traits"></a>

### `MxQuantTraits`

**源码** [`block_epilogue_dynamic_mx_quant.hpp` L39](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L39) · [L42](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L42) · [L60](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L60)

### 功能说明

由输入类型确定 `CalcType`、位运算类型 `IntCalcType`、每个寄存器的元素数 `VF_LEN` 及各目标格式的指数常量。

**继承关系** 无显式基类。主模板只有声明，`bfloat16_t` 和 `half` 分别提供全特化。

### 函数原型

```cpp
template <typename T>
struct MxQuantTraits;

template <> struct MxQuantTraits<bfloat16_t>;
template <> struct MxQuantTraits<half>;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `T` | `typename` | 输入元素类型，选择对应的寄存器宽度和中间类型。 |

| `T` | `CalcType` | `IntCalcType` | `VF_LEN` |
| --- | --- | --- | --- |
| `bfloat16_t` | `bfloat16_t` | `uint16_t` | 128 |
| `half` | `float` | `uint32_t` | 64 |

### 约束说明

`T` 没有默认值。使用成员时必须选用已定义的特化。`half` 输入先转成 FP32 再处理指数位。

### 调用示例

```cpp
// MX Quant AllGather 根据输入类型选择指数掩码和寄存器宽度。
using Traits = Catccos::Epilogue::Block::mx_quant_detail::MxQuantTraits<half>;
constexpr auto expMask = Traits::EXP_MASK;
constexpr uint32_t count = Traits::VF_LEN;
```

[CommBlockMxQuant 中的类型选择](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L57)

## 接口说明

### `GetTargetEmaxField`

**源码** [`block_epilogue_dynamic_mx_quant.hpp` L77](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L77)

### 功能说明

当 `DstType` 为 `float4_e2m1x2_t` 时，返回 BF16 指数字段常量 `0x0100`，其他类型返回 0。

### 函数原型

```cpp
template <typename DstType, typename IntCalcType>
__aicore__ inline constexpr IntCalcType GetTargetEmaxField();
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DstType` | `typename` | 要判断的目标元素类型。 |
| `IntCalcType` | `typename` | 返回值的整数类型。 |

无运行时参数。

### 约束说明

该函数固定取 BF16 路径的常量。若需要 FP32 路径或其他目标格式的指数值，应按输入类型选择 `MxQuantTraits` 中对应的常量。

### 调用示例

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// 读取 BF16 输入转 FP4 E2M1 时的目标指数位。
constexpr auto emax = mx::GetTargetEmaxField<float4_e2m1x2_t, uint16_t>();
```

[四种输出类型的指数选择](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L68)

### `IsFp4Type`

**源码** [`block_epilogue_dynamic_mx_quant.hpp` L87](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L87)

### 功能说明

判断目标是否为两个 4 位元素打包成一个字节的 FP4 类型，返回编译期布尔值。

### 函数原型

```cpp
template <typename DstType>
__aicore__ inline constexpr bool IsFp4Type();
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DstType` | `typename` | 要判断的目标元素类型。 |

无运行时参数。

### 约束说明

仅 `float4_e2m1x2_t` 和 `float4_e1m2x2_t` 返回 `true`。类型比较会保留 `const` 和引用限定。

### 调用示例

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// 根据输出格式计算每个字节容纳的元素数。
constexpr uint32_t packRatio = mx::IsFp4Type<float4_e2m1x2_t>() ? 2 : 1;
```

[CommBlockMxQuant 中的打包比例](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L61)

### `IsFp8Type`

**源码** [`block_epilogue_dynamic_mx_quant.hpp` L93](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L93)

### 功能说明

判断目标是否为支持的 FP8 数据类型，返回编译期布尔值。

### 函数原型

```cpp
template <typename DstType>
__aicore__ inline constexpr bool IsFp8Type();
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DstType` | `typename` | 要判断的目标元素类型。 |

无运行时参数。

### 约束说明

仅 `float8_e4m3_t` 和 `float8_e5m2_t` 返回 `true`。作为缩放因子的 `float8_e8m0_t` 返回 `false`。

### 调用示例

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// 只允许把量化结果写成受支持的 FP8 数据格式。
static_assert(mx::IsFp8Type<float8_e4m3_t>());
```

### `CalcElementInner`

**源码** [`block_epilogue_dynamic_mx_quant.hpp` L103](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L103)

### 功能说明

对掩码选中的 FP32 元素原位舍入，保留负零。E2M1 按指数调整步长，其余分支按 0.25 的步长处理。

### 函数原型

```cpp
template <AscendC::RoundMode roundMode, typename OutType, typename RegFloat, typename RegInt32, typename MaskT>
__aicore__ inline void CalcElementInner(RegFloat& in, RegInt32& maxEle, MaskT mask);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `roundMode` | `AscendC::RoundMode` | 编译期舍入模式，传递给寄存器转换或截断指令。 |
| `OutType` | `typename` | 编译期目标元素类型，决定转换路径。 |

`RegFloat`、`RegInt32` 和 `MaskT` 由实参推导。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `in` | `RegFloat&` | 输入和输出共用的寄存器，函数会原位修改有效元素。 |
| `maxEle` | `RegInt32&` | FP32 的 E2M1 路径用此寄存器与输入按位与，提取指数位。 |
| `mask` | `MaskT` | 指定本次计算有效通道的掩码。 |

### 约束说明

在向量寄存器计算中调用。`in` 和 `maxEle` 分别按 `RegTensor<float>` 和 `RegTensor<int32_t>` 解释。E2M1 路径要求 `maxEle` 已填入 FP32 指数掩码 `0x7F800000`。

### 调用示例

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// 已在向量寄存器中载入 FP32 数据 x，按 mask 选中有效元素。
AscendC::MicroAPI::RegTensor<int32_t> expMask;
AscendC::MicroAPI::Duplicate(expMask, 0x7F800000);
mx::CalcElementInner<AscendC::RoundMode::CAST_RINT, float4_e2m1x2_t>(x, expMask, mask);
```

### `CalcElementQuant`

**源码** [`block_epilogue_dynamic_mx_quant.hpp` L148](../../../../../include/catccos/epilogue/block/block_epilogue_dynamic_mx_quant.hpp#L148)

### 功能说明

将 `in` 乘以缩放因子的倒数，转换到目标格式并把结果打包到字节寄存器 `out`。计算期间会修改 `in`。

### 函数原型

```cpp
template <
    AscendC::RoundMode roundMode, typename OutType, typename CalcType, typename IntCalcType, typename RegCalc,
    typename RegICT, typename RegU8, typename MaskT>
__aicore__ inline void CalcElementQuant(RegCalc& in, RegICT& scaleReprocal, RegICT& maxEle, RegU8& out, MaskT mask);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `roundMode` | `AscendC::RoundMode` | 编译期舍入模式，传递给寄存器转换或截断指令。 |
| `OutType` | `typename` | 编译期目标元素类型，决定转换路径。 |
| `CalcType` | `typename` | 计算元素类型。BF16 路径用 `bfloat16_t`，FP16 输入先转成 `float`。 |
| `IntCalcType` | `typename` | 与 `CalcType` 等宽的整数类型，分别为 `uint16_t` 和 `uint32_t`。 |

`RegCalc`、`RegICT`、`RegU8` 和 `MaskT` 由实参推导。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `in` | `RegCalc&` | 输入和输出共用的寄存器，函数会原位修改有效元素。 |
| `scaleReprocal` | `RegICT&` | 缩放因子倒数的位表示，按 `CalcType` 解释后参与乘法。 |
| `maxEle` | `RegICT&` | FP32 的 E2M1 路径用此寄存器与输入按位与，提取指数位。 |
| `out` | `RegU8&` | 按字节打包的低精度输出寄存器。 |
| `mask` | `MaskT` | 指定本次计算有效通道的掩码。 |

### 约束说明

`scaleReprocal` 存放倒数的位表示。`out` 使用 `RegTensor<uint8_t>`。FP32 路径先调用 [`CalcElementInner`](#calcelementinner)，再经 BF16 转成目标类型。需要复用原始值时先备份 `in`。

### 调用示例

```cpp
namespace mx = Catccos::Epilogue::Block::mx_quant_detail;
// 在向量计算中使用 BF16 数据 x、缩放倒数位和掩码，打包为 FP8。
using Traits = mx::MxQuantTraits<bfloat16_t>;
AscendC::MicroAPI::RegTensor<uint16_t> expMask;
AscendC::MicroAPI::Duplicate(expMask, Traits::EXP_MASK);
AscendC::MicroAPI::RegTensor<uint8_t> packed;
mx::CalcElementQuant<AscendC::RoundMode::CAST_RINT, float8_e4m3_t,
                     Traits::CalcType, Traits::IntCalcType>(
    x, reciprocalBits, expMask, packed, mask);
```

直接依赖　[后处理策略选择](../dispatch_policy.md)

引用此文件　[MX 分组量化](../../comm/block/comm_block_mx_quant.md)
