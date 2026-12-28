# CATCCOS Documentation

[简体中文](README.md) · [Repository](../README_en.md)

CATCCOS combines computation such as matrix multiplication and quantization with communication across NPUs. For example, [AllGather + MatMul](en/operators/implementation_patterns.md) reuses the CATLASS matrix multiplication components and adds cross-rank transfers, task scheduling and synchronization.

## 1 Development

### Workflow

- `01` [Quick start](en/quickstart.md) — Build, run and verify MatMul + ReduceScatter on two NPUs.
- `02` [Template selection guide](en/design/template_selection.md) — Choose Kernel, Block and Tile templates for the operation, device and transport.
- `03` [Host setup and kernel development](en/operators/implementation_patterns.md) · [Assembly example](en/operators/allgather_matmul.md) — Select templates at each layer, from input tensors to kernel launch.
- `04` [Kernel pipeline and cross-core synchronization](en/operators/implementation_patterns.md) — Organize AIC/AIV overlap and slot synchronization.
- `05` [Tile transfers](en/api/comm/tile/tile_remote_copy.md) — Select a direction and transport, then supply the source and destination tensors and layouts.
- `06` [Epilogues](en/api/epilogue/block/README.md) — Add quantization, dequantization or activation after matrix multiplication.

### Debugging and contributing

- [Pre-commit checks](en/pre-commit-guide.md) — Configure and run code checks.

## 2 Operator examples

Use the [operator list](en/operators.md) to choose an example by hardware, data type and transport.

| Example | What it demonstrates |
| --- | --- |
| [AllGather + MatMul](../examples/allgather_matmul/README_en.md) | Gather A from all ranks and write matrix products in source rank order. |
| [QuantMatmul + AllToAll](../examples/ascend950_quant_matmul_alltoall/README_en.md) | Compute in rounds, distribute the product by column and reuse two send buffers. |
| [Hierarchical AllToAll](../examples/ascend950_hierarchical_alltoall/README_en.md) | Select MTE, UDMA or RDMA per peer and transfer data and scales separately. |
| [Dispatch + FFN + Combine](../examples/ascend950_dispatch_ffn_combine/README_en.md) | Route tokens to experts and combine the results in the original token order. |

## 3 Overlapping computation and communication

- `01` [Layered design](en/design/README.md) — Understand the roles of the Host, Kernel, Block and Tile layers.
- `02` [Transports and groups](en/design/transport.md) — Select direction, links and queues.
- `03` [Swizzle policies](en/design/swizzle.md) — Map core and task IDs to matrix blocks and peers.
- `04` [Double buffering](en/design/pipeline.md) — Follow the overlap of computation and transfers in two-rank diagrams.
- `05` [Synchronization](en/design/synchronization.md) — Determine when to read results or reuse a buffer.

## 4 C++ API

Use the [CATCCOS API List](en/api/README.md) to find templates, signatures, parameters and examples by component.

## 5 Frequently asked questions

See the [FAQ](en/FAQ.md) for advice organized by the first stage that fails.
