# BlockEpilogue （按 Tensor 量化）

[English](../../../../en/api/epilogue/block/block_epilogue_per_tensor_quant.md)

> [代码位置](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，使用整个张量共用的缩放因子进行量化。

适用算子　Quant AllGather、Quant AllToAll　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockEpilogue` Specialization](#specialization) | 选择后处理策略、输入输出类型和分块方式。 |
| [`Params`](#params) | 指定输入输出地址和布局。 |
| [`BlockEpilogue`](#catlassepilogueblockblockepilogue) | 根据 UB 容量和缓冲级数计算每个 Tile 的元素数，初始化量化缓冲区。 |
| [`UpdateParams`](#updateparams) | 切换到下一块数据的运行参数，复用已分配的核内资源。 |
| [`CastHighToLow`](#casthightolow) | 将高精度结果转换为低精度输出。 |
| [`BlockEpilogue::operator()`](#blockepilogueoperator) | 将 `gmInput` 中的连续元素乘以 `scaleVal`，转换为目标类型后写入 `params.ptrD`。 |

## 模板参数

<a id="specialization"></a>

### `Catlass::Epilogue::Block::BlockEpilogue`

**源码** [`block_epilogue_per_tensor_quant.hpp` L43](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L43)

### 功能说明

为 Ascend 950 的 Quant AllGather 和 Quant AllToAll 选择整张量量化。

**继承关系** `Catlass::Epilogue::Block::BlockEpilogue` 的类模板偏特化，无显式基类。首个模板实参由[后处理策略](../dispatch_policy.md)指定。

### 函数原型

```cpp
template <
    uint32_t UB_STAGES_, bool IsDynamic_,
    class CType_,
    class DType_,
    class SType_,
    class TileSwizzle_>
class BlockEpilogue<
    Catccos::Epilogue::EpilogueAtlasA5PerTensorQuant<UB_STAGES_, IsDynamic_>, CType_, DType_, SType_, TileSwizzle_>;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `IsDynamic_` | `bool`（策略默认 `false`） | 传递给量化策略的编译期标记。当前实现始终由 `actualBlockShape` 指定处理长度。 |
| `CType_` | `class` | 输入张量的元素类型和布局，布局须为 `RowMajor`。 |
| `DType_` | `class` | 输出张量的元素类型和布局，布局须为 `RowMajor`。 |
| `SType_` | `class` | 缩放因子类型。 |
| `TileSwizzle_` | `class` | 保留的遍历策略类型。当前实现按连续的元素区间分块。 |

### 约束说明

`EpilogueAtlasA5PerTensorQuant` 的第二个参数 `IsDynamic_` 默认为 `false`。其余参数均须指定。`CType_`、`DType_` 使用行主序。

### 调用示例

```cpp
// Quant AllToAll 使用两级 UB，输入和输出类型由算子指定。
using Policy = Catccos::Epilogue::EpilogueAtlasA5PerTensorQuant<2, true>;
using BlockQuant = Catlass::Epilogue::Block::BlockEpilogue<
    Policy, InputType, OutputType, float, TileSchedulerForQuant>;
```

[算子实例化](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h#L83)

## 运行参数

<a id="runtime-params"></a>

### `Params`

**源码** [`block_epilogue_per_tensor_quant.hpp` L75](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L75)

### 功能说明

保存量化块的 GM 地址和布局。

**继承关系** `BlockEpilogue` 的嵌套结构体，无显式基类。

### 函数原型

```cpp
CATLASS_DEVICE Params();
CATLASS_DEVICE Params(
    __gm__ ElementC* ptrC_, LayoutC const& layoutC_,
    __gm__ ElementD* ptrD_, LayoutD const& layoutD_);
```

### 参数说明

构造参数去掉末尾的 `_` 后对应下表中的同名字段。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ptrC` | `__gm__ ElementC* = nullptr` | 参数对象中保存的输入地址。`operator()` 从实参 `gmInput` 读取数据。 |
| `layoutC` | `LayoutC` | 输入的行主序布局，当前实现按连续元素读取。 |
| `ptrD` | `__gm__ ElementD* = nullptr` | 当前输出块在 GM 中的写入起点。 |
| `layoutD` | `LayoutD` | 输出的行主序布局，当前实现按连续元素写回。 |

### 约束说明

默认构造时两个指针为空。量化非空块前须把 `ptrD` 设为当前输出区的起点。输入地址由调用时的 `gmInput` 指定。

### 调用示例

```cpp
// 将本轮量化结果写入对称缓冲区的当前槽。
typename BlockQuant::Params quantParams{
    ptrInput, layoutInput, ptrOutput + blockOffset, layoutSymmetric};
```

## 接口说明

### `BlockEpilogue`

**源码** [`block_epilogue_per_tensor_quant.hpp` L90](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L90)

### 功能说明

按 UB 容量和缓冲级数计算单个 Tile 的元素数，为每级输入和输出分配 UB，并初始化 MTE 与计算之间的事件。

### 函数原型

```cpp
CATLASS_DEVICE BlockEpilogue(Catlass::Arch::Resource<ArchTag>& resource, Params const& params = Params{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核的 UB 缓冲区资源。 |
| `params` | `Params const& = Params{}` | 输入和输出的地址及布局，写回时使用 `ptrD`。 |

### 约束说明

构造时从 UB 起点预留 2 KiB，余下空间须容纳各级输入、输出和共用的缩放缓冲区。Tile 元素数向下对齐到 64 的倍数，至少留出一个完整 Tile。

### 调用示例

```cpp
// Quant AllToAll 在分块循环外初始化，循环内更新目的地址。
BlockQuant quant(resource);
```

[Quant AllToAll 初始化](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L151)

### `UpdateParams`

**源码** [`block_epilogue_per_tensor_quant.hpp` L126](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L126)

### 功能说明

替换对象保存的 [`Params`](#updateparams)，后续调用按新参数计算。不会重新分配 UB 或初始化事件。

### 函数原型

```cpp
CATLASS_DEVICE void UpdateParams(Params const& params_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `params_` | `Params const&` | 输入和输出的地址及布局，写回时使用 `ptrD`。 |

### 约束说明

新参数中的输出指针必须指向容量足够的 GM 区域。该调用不会等待上一块写回完成。

### 调用示例

```cpp
// 切到下一段对称缓冲区，下一次量化会写入新的 ptrD。
quant.UpdateParams(quantParams);
```

### `CastHighToLow`

**源码** [`block_epilogue_per_tensor_quant.hpp` L129](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L129)

### 功能说明

在向量函数中将 UB 中的高精度结果转换为低精度输出，写入 `dst`。

### 函数原型

```cpp
template <typename ElementD, typename ElementScale>
static __simd_vf__ inline void CastHighToLow(
    __ubuf__ ElementD* dst, __ubuf__ ElementScale* src, const uint32_t calCount);
```

### 参数说明

`ElementScale` 和 `ElementD` 是函数模板参数，分别指定转换前和转换后的元素类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `dst` | `__ubuf__ ElementD*` | UB 中存放低精度输出的起始地址。 |
| `src` | `__ubuf__ ElementScale*` | UB 中待转换数据的起始地址。 |
| `calCount` | `const uint32_t` | 本次计算的有效元素数。 |

### 约束说明

使用 `AscendC::VF_CALL` 调用。`float` 输入可转 FP16、BF16、FP8 E4M3、FP8 E5M2 或 HiFloat8。`half` 输入可转上述两种 FP8 或 HiFloat8。两块 UB 都应按向量访存宽度预留尾部空间。

### 调用示例

```cpp
// 在 BlockEpilogue 内部，将已乘缩放因子的结果转换到输出 UB。
AscendC::VF_CALL<CastHighToLow<ElementD, ElementScale>>(outputLocal, scaleLocal, processNum);
```

[量化内部调用](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L279)

### `BlockEpilogue::operator()`

**源码** [`block_epilogue_per_tensor_quant.hpp` L237](../../../../../include/catccos/epilogue/block/block_epilogue_per_tensor_quant.hpp#L237)

### 功能说明

将 `gmInput` 中连续的 `actualBlockShape` 个元素乘以同一 `scaleVal`，转换后写入 `params.ptrD`。

### 函数原型

```cpp
CATLASS_DEVICE void operator()(
    uint32_t const& actualBlockShape,
    AscendC::GlobalTensor<ElementCompute> const& gmInput,
    ElementScale const& scaleVal,
    Callback&& callback = Callback{});
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `actualBlockShape` | `uint32_t const&` | 本次处理的元素总数。为 0 时仅执行回调。 |
| `gmInput` | `AscendC::GlobalTensor<ElementCompute> const&` | 输入张量在当前块的起点。 |
| `scaleVal` | `ElementScale const&` | 整张量共用的乘法缩放因子。 |
| `callback` | `Callback&& = Callback{}` | 在检查处理长度和读取输入之前调用一次。 |

### 约束说明

本次处理的元素须在 GM 中连续。函数按元素偏移读写，跳过行间填充时由调用方分段。长度为 0 时仅执行一次回调。

### 调用示例

```cpp
// 为当前目的卡读取缩放因子，量化后再通知通信核。
auto scaleVal = gmScales.GetValue(processRankIdx);
quant(actualBlockSize, gmInput[srcOffset], scaleVal);
```

[Quant AllToAll 的分块处理](../../../../../include/catccos/comm/kernel/quant_alltoall.hpp#L184)

## 样例与源码

- [`ascend950_quant_allgather`](../../../../../examples/ascend950_quant_allgather/README.md) · [`quant_allgather_device.h`](../../../../../examples/ascend950_quant_allgather/quant_allgather_device.h)
- [`ascend950_quant_alltoall`](../../../../../examples/ascend950_quant_alltoall/README.md) · [`quant_alltoall_device.h`](../../../../../examples/ascend950_quant_alltoall/quant_alltoall_device.h)

直接依赖　[后处理策略选择](../dispatch_policy.md)
