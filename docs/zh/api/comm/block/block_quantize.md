# BlockQuantizeBf16Fp8 / BlockQuantizeBf16Int8

[English](../../../../en/api/comm/block/block_quantize.md)

> [代码位置](../../../../../include/catccos/comm/block/block_quantize.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

Dispatch 算子的 Block 层行量化实现，适用于 Ascend 950PR&950DT 系列产品 平台。

适用算子　Dispatch　·　模型类型　MoE

每个核从自身核号对应的行开始，按参与核数跨行处理。若 `CanImplement(hidden)` 为假或参与核数为 0，函数直接返回。其他核读取输出前，调用方需完成核间同步。

**继承关系** `BlockQuantizeBf16Fp8`、`BlockQuantizeBf16Int8` 是两个独立的非模板类。两者的 `ArchTag` 都是 `Catlass::Arch::Ascend950` 的别名。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockQuantizeBf16Fp8::PaddedHidden`](#blockquantizebf16fp8paddedhidden) | 将 `hidden` 向上对齐到 128 个元素，返回 UB 中的行宽。 |
| [`BlockQuantizeBf16Fp8::CanImplement`](#blockquantizebf16fp8canimplement) | 检查行宽是否为正，且填充后所需的临时空间能否放入 UB。 |
| [`BlockQuantizeBf16Fp8::operator()`](#blockquantizebf16fp8operator) | 按行量化 BF16 输入，同时写出量化值和各行缩放因子。 |
| [`BlockQuantizeBf16Int8::PaddedHidden`](#blockquantizebf16int8paddedhidden) | 将 `hidden` 向上对齐到 128 个元素，返回 UB 中的行宽。 |
| [`BlockQuantizeBf16Int8::CanImplement`](#blockquantizebf16int8canimplement) | 检查行宽是否为正，且填充后所需的临时空间能否放入 UB。 |
| [`BlockQuantizeBf16Int8::operator()`](#blockquantizebf16int8operator) | 按行量化 BF16 输入，同时写出量化值和各行缩放因子。 |

## 接口说明

### `BlockQuantizeBf16Fp8::PaddedHidden`

**源码** [`block_quantize.hpp` L27](../../../../../include/catccos/comm/block/block_quantize.hpp#L27) · `Catccos::Comm::Block`

### 功能说明

将 `hidden` 向上对齐到 128 个元素，返回 UB 中的行宽。

### 函数原型

```cpp
static uint32_t PaddedHidden(uint32_t hidden);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |

### 约束说明

`hidden` 按元素计。取整后的宽度仅用于 UB 分配，GM 中仍按真实列数排布。

### 调用示例

```cpp
// 130 列向上对齐到 256 列。
auto padded = BlockQuantizeBf16Fp8::PaddedHidden(130);
```

### `BlockQuantizeBf16Fp8::CanImplement`

**源码** [`block_quantize.hpp` L33](../../../../../include/catccos/comm/block/block_quantize.hpp#L33) · `Catccos::Comm::Block`

### 功能说明

检查行宽是否为正，且填充后所需的临时空间能否放入 UB。

### 函数原型

```cpp
static bool CanImplement(uint32_t hidden);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |

### 约束说明

`hidden` 须大于 0。对齐后须满足 `2048 + 3 × PaddedHidden(hidden) + 32 ≤ UB_SIZE`。

### 调用示例

```cpp
// 在下发量化任务前核对单行所需的 UB 容量。
bool fits = BlockQuantizeBf16Fp8::CanImplement(hidden);
```

### `BlockQuantizeBf16Fp8::operator()`

**源码** [`block_quantize.hpp` L40](../../../../../include/catccos/comm/block/block_quantize.hpp#L40) · `Catccos::Comm::Block`

### 功能说明

逐行将 BF16 Token 量化成 FP8 E4M3FN，同时写出每行的 FP32 缩放因子。

### 函数原型

```cpp
void operator()(
    Catlass::Arch::Resource<ArchTag>& resource, GM_ADDR input, GM_ADDR output, GM_ADDR scales, uint32_t rows,
    uint32_t hidden, uint32_t aicoreIdx, uint32_t aicoreNum) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `input` | `GM_ADDR` | 行主序 BF16 输入，形状为 `[rows, hidden]`。 |
| `output` | `GM_ADDR` | 行主序 FP8 E4M3FN 输出，形状与输入相同。 |
| `scales` | `GM_ADDR` | 长度为 `rows` 的 FP32 反量化缩放向量。每行用 量化值 × `scale` 近似还原输入。 |
| `rows` | `uint32_t` | 本次处理的有效行数。 |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |
| `aicoreIdx` | `uint32_t` | 参与本次分工的逻辑核号，从 0 开始。 |
| `aicoreNum` | `uint32_t` | 参与分工的逻辑核数，用作循环步长。 |

### 约束说明

须先通过 `CanImplement(hidden)`，且 `aicoreIdx < aicoreNum`。各核按行交错处理，其他核读取结果前由调用方同步。

### 调用示例

```cpp
// Dispatch 打包前，每个 AIV 核量化分给自己的 Token。
BlockQuantizeBf16Fp8 quantize;
quantize(resource, input, output, scales, rows, hidden, aicoreIdx, aicoreNum);
```

### `BlockQuantizeBf16Int8::PaddedHidden`

**源码** [`block_quantize.hpp` L108](../../../../../include/catccos/comm/block/block_quantize.hpp#L108) · `Catccos::Comm::Block`

### 功能说明

将 `hidden` 向上对齐到 128 个元素，返回 UB 中的行宽。

### 函数原型

```cpp
static uint32_t PaddedHidden(uint32_t hidden);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |

### 约束说明

`hidden` 按元素计。取整后的宽度仅用于 UB 分配，GM 中仍按真实列数排布。

### 调用示例

```cpp
// 130 列向上对齐到 256 列。
auto padded = BlockQuantizeBf16Int8::PaddedHidden(130);
```

### `BlockQuantizeBf16Int8::CanImplement`

**源码** [`block_quantize.hpp` L114](../../../../../include/catccos/comm/block/block_quantize.hpp#L114) · `Catccos::Comm::Block`

### 功能说明

检查行宽是否为正，且填充后所需的临时空间能否放入 UB。

### 函数原型

```cpp
static bool CanImplement(uint32_t hidden);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |

### 约束说明

`hidden` 须大于 0。对齐后须满足 `2048 + 11 × PaddedHidden(hidden) + 32 ≤ UB_SIZE`。

### 调用示例

```cpp
// 在下发量化任务前核对单行所需的 UB 容量。
bool fits = BlockQuantizeBf16Int8::CanImplement(hidden);
```

### `BlockQuantizeBf16Int8::operator()`

**源码** [`block_quantize.hpp` L122](../../../../../include/catccos/comm/block/block_quantize.hpp#L122) · `Catccos::Comm::Block`

### 功能说明

逐行将 BF16 Token 量化成 INT8，同时写出每行的 FP32 缩放因子。

### 函数原型

```cpp
void operator()(
    Catlass::Arch::Resource<ArchTag>& resource, GM_ADDR input, GM_ADDR output, GM_ADDR scales, uint32_t rows,
    uint32_t hidden, uint32_t aivIdx, uint32_t aivNum) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `input` | `GM_ADDR` | 行主序 BF16 输入，形状为 `[rows, hidden]`。 |
| `output` | `GM_ADDR` | 行主序 INT8 输出，形状与输入相同。 |
| `scales` | `GM_ADDR` | 长度为 `rows` 的 FP32 反量化缩放向量。每行用 量化值 × `scale` 近似还原输入。 |
| `rows` | `uint32_t` | 本次处理的有效行数。 |
| `hidden` | `uint32_t` | 每个 Token 的有效特征数。 |
| `aivIdx` | `uint32_t` | 参与本次分工的逻辑核号，从 0 开始。 |
| `aivNum` | `uint32_t` | 参与分工的逻辑核数，用作循环步长。 |

### 约束说明

须先通过 `CanImplement(hidden)`，且 `aivIdx < aivNum`。各核按行交错处理，其他核读取结果前由调用方同步。

### 调用示例

```cpp
// Dispatch 打包前，每个 AIV 核量化分给自己的 Token。
BlockQuantizeBf16Int8 quantize;
quantize(resource, input, output, scales, rows, hidden, aivIdx, aivNum);
```

## 样例与源码

- [`ascend950_dispatch`](../../../../../examples/ascend950_dispatch/README.md) · [`ascend950_dispatch_host.h`](../../../../../examples/ascend950_dispatch/ascend950_dispatch_host.h)
