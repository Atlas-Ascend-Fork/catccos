# CATCCOS API List

[简体中文](../../zh/api/README.md)

Find interfaces in `include/catccos` by component. `DeviceDGemm` wraps a fused Kernel on the host. A Kernel combines compute Blocks, communication Blocks, compute and communication schedulers, and an optional epilogue Block. The `Arch` component provides communication backends. Start with the [template selection guide](../design/template_selection.md) to assemble an operator.

| Component category | Description |
| --- | --- |
| [dgemm/device](dgemm/device/README.md) | Convert host arguments to device parameters, query workspace size and launch a kernel on a stream. |
| [dgemm/kernel](dgemm/kernel/README.md) | Select a fused matrix multiplication and collective operation by the order of computation and communication. |
| [dgemm/block](dgemm/block/README.md) | Select a matrix multiplication policy. Schedule compute and writeback by matrix shape or token count per expert. |
| [dgemm/tile](dgemm/tile/README.md) | Choose GM-to-L1 copies and NZ padding for matrices A and B. |
| [comm/kernel](comm/kernel/README.md) | Run hierarchical AllToAll, cross-rank barriers, quantized transfers or token dispatch. |
| [comm/block](comm/block/README.md) | Select a transfer policy, assign peers and blocks to cores and schedule copies within each block. |
| [comm/tile](comm/tile/README.md) | Read or write a tile, publish a ready flag or wait for a peer. |
| [epilogue/block](epilogue/block/README.md) | Choose an epilogue for quantization, dequantization or SwiGLU activation. |
| [arch](arch/README.md) | Access communication buffers and synchronize ranks through SHMEM, HCCL or HCOMM. |
| [layout](layout/README.md) | Convert row, column and rank coordinates to offsets in a distributed matrix. |
| [detail](detail/README.md) | Define transfer directions and engines or calculate workspace and UB requirements for expert operators. |
| [catccos](README.md) | Construct distributed coordinates and calculate strides, capacity and padded matrix layouts. |
