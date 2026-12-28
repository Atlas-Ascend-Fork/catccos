# CommBlockMxQuant

[English](../../../../en/api/comm/block/comm_block_mx_quant.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，按 MX 分组量化数据并生成缩放因子。

适用算子　MX Quant AllGather　·　模型类型　通用

**继承关系** `CommBlockMxQuant` 是类模板。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`CommBlockMxQuant`](#commblockmxquant) | 根据每行的列数划分输入、量化输出和缩放因子所用的 UB 空间。 |
| [`InitBlockLoop`](#initblockloop) | 开始分块循环前初始化搬运所需的同步事件。 |
| [`FinalizeBlockLoop`](#finalizeblockloop) | 块循环结束后收尾，保证后续操作可复用核内资源。 |
| [`CommBlockMxQuant::operator()`](#commblockmxquantoperator) | 分组量化输入块，分别写出量化值和共享指数。 |
| [`QuantFromUb`](#quantfromub) | 从 UB 读取已就绪的输入，写出 MX 数据与缩放因子。 |
| [`QuantFromUb2D`](#quantfromub2d) | 按二维分块量化 UB 中的数据，分开写出数据和缩放因子。 |
| [`QuantScatterPacked`](#quantscatterpacked) | 按展开后的行索引把量化结果写入打包区。 |

## 模板参数

```cpp
template <uint32_t UB_STAGES_, uint32_t BLOCK_SIZE_, int64_t ROUND_MODE_, class CType_, class DType_>
class CommBlockMxQuant;
```

### [`CommBlockMxQuant`](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L42)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `BLOCK_SIZE_` | `uint32_t` | 共享一个缩放因子的量化分组长度。 |
| `ROUND_MODE_` | `int64_t` | 浮点数向目标精度转换时的舍入模式。 |
| `CType_` | `class` | 量化输入的元素类型和布局。 |
| `DType_` | `class` | 量化结果的元素类型和布局。 |

## 运行参数

### [`Params`](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L83)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `N` | `uint32_t = 0` | 量化矩阵的列数。 |

## 接口说明

### `CommBlockMxQuant`

**源码** [`comm_block_mx_quant.hpp` L91](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L91) · `Catccos::Comm::Block`

### 功能说明

根据每行的列数划分输入、量化输出和缩放因子所用的 UB 空间。

### 函数原型

```cpp
CommBlockMxQuant(Catlass::Arch::Resource<ArchTag>& resource, Params const& params = Params{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `params` | `Params const& = Params{}` | 当前特化的配置，字段见本页的运行参数。 |

### 约束说明

实际量化时 `N` 要大于 0 且能被 `BLOCK_SIZE_` 整除。输入、输出与临时区须能容纳一行。

### 调用示例

```cpp
// 按每个 Token 的列数分配量化和 scale 缓冲区。
typename BlockMxQuant::Params params{n};
BlockMxQuant quant(resource, params);
```

### `InitBlockLoop`

**源码** [`comm_block_mx_quant.hpp` L131](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L131) · `Catccos::Comm::Block`

### 功能说明

开始分块循环前初始化搬运所需的同步事件。

### 函数原型

```cpp
void InitBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

首次量化前调用一次，为各阶段建立 Vector 与 MTE 的握手事件。

### 调用示例

```cpp
// 在首块量化前打开各阶段的读写通道。
quant.InitBlockLoop();
```

### `FinalizeBlockLoop`

**源码** [`comm_block_mx_quant.hpp` L146](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L146) · `Catccos::Comm::Block`

### 功能说明

块循环结束后收尾，保证后续操作可复用核内资源。

### 函数原型

```cpp
void FinalizeBlockLoop();
```

### 参数说明

无显式参数。

### 约束说明

在所有量化块提交后调用。只等待本核阶段事件，不代替跨卡同步。

### 调用示例

```cpp
// 末块写回后，确认所用的 UB 槽均已归还。
quant.FinalizeBlockLoop();
```

### `CommBlockMxQuant::operator()`

**源码** [`comm_block_mx_quant.hpp` L155](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L155) · `Catccos::Comm::Block`

### 功能说明

分组量化输入块，分别写出量化值和共享指数。

### 函数原型

```cpp
void operator()(
    AscendC::GlobalTensor<ElementC> const& gmInput, LayoutC const& layoutInput,
    AscendC::GlobalTensor<ElementD> const& gmQuantOut, LayoutD const& layoutQuantOut,
    AscendC::GlobalTensor<ElementScale> const& gmScaleOut, LayoutD const& layoutScaleOut,
    Catlass::MatrixCoord const& actualBlockShape);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmInput` | `AscendC::GlobalTensor<ElementC> const&` | 输入张量在当前块的起点。 |
| `layoutInput` | `LayoutC const&` | 对应矩阵的逻辑形状和各维步长，供计算块地址使用。 |
| `gmQuantOut` | `AscendC::GlobalTensor<ElementD> const&` | GM 中量化数据的写入位置。 |
| `layoutQuantOut` | `LayoutD const&` | 量化数据的布局，用于计算写入行的起始地址。 |
| `gmScaleOut` | `AscendC::GlobalTensor<ElementScale> const&` | GM 中各量化组共享的 E8M0 缩放因子写入位置。 |
| `layoutScaleOut` | `LayoutD const&` | 缩放因子的布局，用于计算写入行的起始地址。 |
| `actualBlockShape` | `Catlass::MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |

### 约束说明

每行按构造时的 `N` 列处理，量化结果与缩放因子分别写入两个目标张量。

### 调用示例

```cpp
// MX Quant AllGather 先在本卡生成数据和缩放因子。
quant(gmInput, layoutInput, gmQuantOut, layoutQuantOut, gmScaleOut, layoutScaleOut, actualBlockShape);
```

### `QuantFromUb`

**源码** [`comm_block_mx_quant.hpp` L210](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L210) · `Catccos::Comm::Block`

### 功能说明

从 UB 读取已就绪的输入，写出 MX 数据与缩放因子。

### 函数原型

```cpp
void QuantFromUb(
    AscendC::LocalTensor<ElementC> const& ubInput, AscendC::GlobalTensor<ElementD> const& gmQuantOut,
    LayoutD const& layoutQuantOut, AscendC::GlobalTensor<ElementScale> const& gmScaleOut,
    LayoutD const& layoutScaleOut, Catlass::MatrixCoord const& actualBlockShape);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ubInput` | `AscendC::LocalTensor<ElementC> const&` | 已搬入本核 UB 的输入数据。 |
| `gmQuantOut` | `AscendC::GlobalTensor<ElementD> const&` | GM 中量化数据的写入位置。 |
| `layoutQuantOut` | `LayoutD const&` | 量化数据的布局，用于计算写入行的起始地址。 |
| `gmScaleOut` | `AscendC::GlobalTensor<ElementScale> const&` | GM 中各量化组共享的 E8M0 缩放因子写入位置。 |
| `layoutScaleOut` | `LayoutD const&` | 缩放因子的布局，用于计算写入行的起始地址。 |
| `actualBlockShape` | `Catlass::MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |

### 约束说明

输入位于 UB，逐行量化。各行紧密排列，每行含 `N` 个元素。

### 调用示例

```cpp
// 上一步已将输入写入 UB，可跳过从 GM 读入。
quant.QuantFromUb(ubInput, gmQuantOut, layoutQuantOut, gmScaleOut, layoutScaleOut, actualBlockShape);
```

### `QuantFromUb2D`

**源码** [`comm_block_mx_quant.hpp` L253](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L253) · `Catccos::Comm::Block`

### 功能说明

按二维分块量化 UB 中的数据，分开写出数据和缩放因子。

### 函数原型

```cpp
void QuantFromUb2D(
    AscendC::LocalTensor<ElementC> const& ubInput, AscendC::GlobalTensor<ElementD> const& gmQuantOut,
    LayoutD const& layoutQuantOut, AscendC::GlobalTensor<ElementScale> const& gmScaleOut,
    LayoutD const& layoutScaleOut, Catlass::MatrixCoord const& actualBlockShape);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ubInput` | `AscendC::LocalTensor<ElementC> const&` | 已搬入本核 UB 的输入数据。 |
| `gmQuantOut` | `AscendC::GlobalTensor<ElementD> const&` | GM 中量化数据的写入位置。 |
| `layoutQuantOut` | `LayoutD const&` | 量化数据的布局，用于计算写入行的起始地址。 |
| `gmScaleOut` | `AscendC::GlobalTensor<ElementScale> const&` | GM 中各量化组共享的 E8M0 缩放因子写入位置。 |
| `layoutScaleOut` | `LayoutD const&` | 缩放因子的布局，用于计算写入行的起始地址。 |
| `actualBlockShape` | `Catlass::MatrixCoord const&` | `[row, column]`，二维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |

### 约束说明

输入块须连续。行数超过 `tileRows` 或每行 scale 数大于 32 时回退到逐行路径。

### 调用示例

```cpp
// 一次处理连续多行并通过二维拷贝写回。
quant.QuantFromUb2D(ubInput, gmQuantOut, layoutQuantOut, gmScaleOut, layoutScaleOut, actualBlockShape);
```

### `QuantScatterPacked`

**源码** [`comm_block_mx_quant.hpp` L318](../../../../../include/catccos/comm/block/comm_block_mx_quant.hpp#L318) · `Catccos::Comm::Block`

### 功能说明

按展开后的行索引把量化结果写入打包区。

### 函数原型

```cpp
void QuantScatterPacked(
    AscendC::GlobalTensor<ElementC> const& gmInput, AscendC::GlobalTensor<int32_t> const& gmExpandedRowIdx,
    AscendC::GlobalTensor<uint8_t> const& gmPackedOut, uint32_t tokenBegin, uint32_t tokenCount, uint32_t topK);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmInput` | `AscendC::GlobalTensor<ElementC> const&` | 输入张量在当前块的起点。 |
| `gmExpandedRowIdx` | `AscendC::GlobalTensor<int32_t> const&` | 按原始 Token 行号和路由序号索引的输出行号表。若目标行号为负，跳过该路由。 |
| `gmPackedOut` | `AscendC::GlobalTensor<uint8_t> const&` | 打包输出区。每行依次存放量化值、E8M0 缩放因子，行步长按 32 字节对齐。 |
| `tokenBegin` | `uint32_t` | 首个待量化 Token 在原始输入中的行号。 |
| `tokenCount` | `uint32_t` | 从 `tokenBegin` 开始处理的 Token 数。 |
| `topK` | `uint32_t` | 每个 Token 选中的专家数。 |

### 约束说明

目标行按 32 字节对齐，顺序为 FP8 数据、E8M0 缩放因子、填充。负目标行号会被跳过。

### 调用示例

```cpp
// 每个 Token 量化一次，结果散布到路由表指定的多个行槽。
quant.QuantScatterPacked(gmInput, gmExpandedRowIdx, gmPackedOut, tokenBegin, tokenCount, topK);
```

## 样例与源码

- [`ascend950_mx_quant_allgather`](../../../../../examples/ascend950_mx_quant_allgather/README.md) · [`mx_quant_allgather_device.h`](../../../../../examples/ascend950_mx_quant_allgather/mx_quant_allgather_device.h)

直接依赖　[动态 MX 量化工具](../../epilogue/block/block_epilogue_dynamic_mx_quant.md)
