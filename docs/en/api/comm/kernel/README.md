# Communication Kernels

[简体中文](../../../../zh/api/comm/kernel/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/comm/kernel) · [CATCCOS API List](../../README.md) · [Template Selection Guide](../../../design/template_selection.md) · [Operator Examples](../../../operators.md)

These kernels implement hierarchical AllToAll, synchronization across all ranks, quantized communication, and token dispatch.

## API List

| Component | Description |
| --- | --- |
| [Dispatch](ascend950_dispatch.md) | Ascend 950PR&950DT series products. Stages and dispatches quantized tokens by destination rank. The example uses this kernel when `M ≥ 512`. |
| [Dispatch Direct](ascend950_dispatch_direct.md) | Ascend 950PR&950DT series products. Writes quantized tokens directly to their destinations. The example uses this kernel when `M < 512`. |
| [HierarchicalAllToAll](ascend950_hierarchical_alltoall.md) | Ascend 950PR&950DT series products. Selects MTE, UDMA, or RDMA by destination rank and exchanges payloads and scales separately. |
| [HierarchicalBarrier](ascend950_hierarchical_barrier.md) | Ascend 950PR&950DT series products. Exchanges arrival flags across all ranks, doubling the communication distance each round. |
| [MX Quant AllGather](mx_quant_allgather.md) | Ascend 950PR&950DT series products. Gathers MX-quantized data and group scales from all ranks. |
| [Quant AllGather](quant_allgather.md) | Ascend 950PR&950DT series products. Quantizes the local input with a shared scale and gathers the results from all ranks. |
| [Quant AllToAll](quant_alltoall.md) | Ascend 950PR&950DT series products. Splits and quantizes the input by destination rank, then exchanges the quantized data. |

## API Breakdown

Communication kernels are in `Catccos::Comm::Kernel`. For example, with `HierarchicalAllToAll`, the host prepares symmetric workspace and converts the arguments. The device divides the work by core type.

| Member | Role |
| --- | --- |
| [`BlockComm_`, `BlockCommScale_`](ascend950_hierarchical_alltoall.md#template-parameters) | Two communication blocks transfer the payload and scales separately. Both use the scheduling policy specified by `BlockCommScheduler_`. |
| [`Arguments`](ascend950_hierarchical_alltoall.md#kernel-parameters) | The host supplies the matrix dimensions per peer, local rank index, total rank count, send and receive addresses for data and scales, queue count, and epoch. |
| [`GetWorkspaceSize()`](ascend950_hierarchical_alltoall.md#kernel-parameters) | Returns the notification buffer size in bytes based on the rank count. The caller allocates symmetric workspaces of equal size on all ranks and clears them before first use. |
| [`ToUnderlyingArguments()`](ascend950_hierarchical_alltoall.md#kernel-parameters) | Converts `Arguments` and the workspace address to device-side `Params` and computes separate per-peer shard strides for the payload and scales. |
| [`operator()<AscendC::AIV>`](ascend950_hierarchical_alltoall.md#class-template-overview) | Each active core sends the payload and scales to one peer and publishes a ready flag. AIV core 0 aggregates all flags received locally. |
| [`operator()<AscendC::AIC>`](ascend950_hierarchical_alltoall.md#class-template-overview) | AIC core 0 waits for local reception to complete. Use the separate [`HierarchicalBarrier`](ascend950_hierarchical_barrier.md) to check that all ranks have reached the same synchronization point. |

For [`MxQuantAllGather`](mx_quant_allgather.md), [`QuantAllGather`](quant_allgather.md), and [`QuantAllToAll`](quant_alltoall.md), the caller constructs `Params` directly and invokes `operator()(Params&)`.
