# 后处理 Block

[English](../../../../en/api/epilogue/block/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/epilogue/block) · [CATCCOS API 列表](../../README.md) · [算子样例](../../../operators.md)

执行量化、反量化和 SwiGLU 激活。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [后处理调度策略](../dispatch_policy.md) | 为量化、反量化或 SwiGLU 选择实现和缓冲级数。 |
| [MxQuantTraits 与 MX 动态量化接口](block_epilogue_dynamic_mx_quant.md) | 计算 MX 分组的共享指数与量化值。 |
| [BlockEpilogue （按 Tensor 量化）](block_epilogue_per_tensor_quant.md) | 使用整个张量共用的缩放因子进行量化。 |
| [BlockEpilogue （按 Token 反量化）](block_epilogue_per_token_dequant.md) | MatMul Dequant ReduceScatter Write 算子的 Block 层逐 Token 反量化实现，适用于 Atlas A2 / Atlas A3 平台。 |
| [BlockEpilogue （按 Token 反量化与 SwiGLU）](block_epilogue_per_token_dequant_swiglu.md) | 对每个 Token 反量化后执行 SwiGLU 激活。 |
| [BlockEpilogue （寄存器 SwiGLU）](block_epilogue_regbase_swiglu.md) | Dispatch FFN Combine 算子的 Block 层 SwiGLU 激活实现，适用于 Ascend 950PR&950DT 系列产品 平台。 |

## API 拆解

### BlockEpilogue

`Catlass::Epilogue::Block` 下的 `BlockEpilogue` 以[后处理策略](../dispatch_policy.md)为第一个模板参数，结合输入输出类型选择特化。按张量量化时，先用核内资源和 `Params` 构造对象，再调用 `operator()` 处理当前块。

| 核心成员 | 功能 |
| --- | --- |
| [`BlockEpilogue`](block_epilogue_per_tensor_quant.md#接口说明) | 按张量量化时，根据 UB 容量和缓冲级数确定每次能处理的元素数。 |
| [`Params`](block_epilogue_per_tensor_quant.md#runtime-params) · [`UpdateParams`](block_epilogue_per_tensor_quant.md#接口说明) | 按张量量化时，`Params` 保存地址和布局。切换输出块时，调用 `UpdateParams` 更新目标地址，复用核内缓冲区。 |
| [`operator()`](block_epilogue_per_tensor_quant.md#接口说明) （按 Tensor 量化） | 读取 `gmInput` 中的 `actualBlockShape` 个元素，乘以 `scaleVal` 后转换类型，写入 `params.ptrD`。 |
| [`operator()`](block_epilogue_per_token_dequant.md#接口说明) （按 Token 反量化） | 根据块偏移 `blockOffset` 找到对应的逐列和逐 Token 缩放值，将反量化结果写入 `gmBlockD`。 |
| [`operator()`](block_epilogue_per_token_dequant_swiglu.md#接口说明) (SwiGLU) | 将输入 Tile 按列平分，计算 `SiLU(前半块) × 后半块`，输出列数减半。需要逐 Token 反量化时，每个 Tile 取一行，先用 `gmBlockPerTokenScale` 缩放再激活。 |
| [`ComputeFromUb`](block_epilogue_regbase_swiglu.md#接口说明) （寄存器 SwiGLU） | 两路 BF16 输入已在 UB 时，可直接调用此静态方法，将激活结果写到 UB 中的 `dstTensor`。 |

### 动态 MX 量化

`Catccos::Epilogue::Block::mx_quant_detail` 提供寄存器级函数。调用方需提前准备每组缩放因子的倒数。

| 核心成员 | 功能 |
| --- | --- |
| [`MxQuantTraits<T>`](block_epilogue_dynamic_mx_quant.md#traits) | 根据输入类型 `bfloat16_t` 或 `half` 选择计算类型 `CalcType`、整数类型 `IntCalcType` 和每次处理的元素数 `VF_LEN`。 |
| [`CalcElementQuant`](block_epilogue_dynamic_mx_quant.md#接口说明) | 对 `mask` 选中的元素乘以缩放因子的倒数，转换成 `OutType`，将量化值打包到字节寄存器 `out`。 |
