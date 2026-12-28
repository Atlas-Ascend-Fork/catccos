# Epilogue blocks

[简体中文](../../../../zh/api/epilogue/block/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/epilogue/block) · [CATCCOS API List](../../README.md) · [Operator examples](../../../operators.md)

Perform quantization, dequantization or SwiGLU activation.

## API List

| Component | Description |
| --- | --- |
| [Epilogue Dispatch Policies](../dispatch_policy.md) | Choose the implementation and buffer stages for quantization, dequantization or SwiGLU. |
| [MxQuantTraits and MX Quantization Functions](block_epilogue_dynamic_mx_quant.md) | Compute the shared exponent and quantized values for each MX group. |
| [BlockEpilogue (Per-Tensor Quant)](block_epilogue_per_tensor_quant.md) | Quantize with a single scale for the entire tensor. |
| [BlockEpilogue (Per-Token Dequant)](block_epilogue_per_token_dequant.md) | Block implementation of per-token dequantization for MatMul Dequant ReduceScatter Write on Atlas A2 and Atlas A3. |
| [BlockEpilogue (Per-Token Dequant and SwiGLU)](block_epilogue_per_token_dequant_swiglu.md) | Dequantize each token and apply SwiGLU. |
| [BlockEpilogue (Register-Based SwiGLU)](block_epilogue_regbase_swiglu.md) | Block implementation of SwiGLU for Dispatch FFN Combine on Ascend 950PR&950DT series products. |

## API Breakdown

### BlockEpilogue

`BlockEpilogue` in `Catlass::Epilogue::Block` selects a specialization by the [epilogue policy](../dispatch_policy.md) in its first template argument and by the input and output types. For per-tensor quantization, construct it with core resources and `Params`, then call `operator()` on the current block.

| Key member | Purpose |
| --- | --- |
| [`BlockEpilogue`](block_epilogue_per_tensor_quant.md#api-reference) | For per-tensor quantization, use UB capacity and buffer stages to determine the element count per iteration. |
| [`Params`](block_epilogue_per_tensor_quant.md#runtime-params) · [`UpdateParams`](block_epilogue_per_tensor_quant.md#api-reference) | For per-tensor quantization, `Params` stores addresses and layouts. Call `UpdateParams` to switch output blocks and reuse on-core buffers. |
| [`operator()`](block_epilogue_per_tensor_quant.md#api-reference) (Per-Tensor Quant) | Read `actualBlockShape` elements from `gmInput`, multiply by `scaleVal`, convert the type and write to `params.ptrD`. |
| [`operator()`](block_epilogue_per_token_dequant.md#api-reference) (Per-Token Dequant) | Use `blockOffset` to locate the per-column and per-token scales. Write the dequantized result to `gmBlockD`. |
| [`operator()`](block_epilogue_per_token_dequant_swiglu.md#api-reference) (SwiGLU) | Split each input tile evenly by column and compute `SiLU`(first half) × second half, halving the column count. For per-token dequantization, process one row per tile and scale with `gmBlockPerTokenScale` before activation. |
| [`ComputeFromUb`](block_epilogue_regbase_swiglu.md#api-reference) (Register-Based SwiGLU) | When both BF16 inputs reside in UB, call this static method to write the activation to `dstTensor` in UB. |

### Dynamic MX quantization

`Catccos::Epilogue::Block::mx_quant_detail` provides register-level functions. Prepare the reciprocal of each group scale before calling.

| Key member | Purpose |
| --- | --- |
| [`MxQuantTraits<T>`](block_epilogue_dynamic_mx_quant.md#traits) | Select `CalcType`, `IntCalcType` and the elements per operation `VF_LEN` from the input type `bfloat16_t` or `half`. |
| [`CalcElementQuant`](block_epilogue_dynamic_mx_quant.md#api-reference) | Multiply the elements selected by `mask` by the reciprocal scale, convert to `OutType` and pack into the byte register `out`. |
