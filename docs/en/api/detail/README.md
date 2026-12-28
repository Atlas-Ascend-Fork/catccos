# Transfer types and expert workspace

[简体中文](../../../zh/api/detail/README.md)

> [Source](../../../../include/catccos/detail) · [CATCCOS API List](../README.md) · [Operator examples](../../operators.md)

Transfer enums are in `Catccos::detail`. Expert workspace and unified buffer (UB) calculations are in `Catccos::Detail`.

## API List

| Component | Description |
| --- | --- |
| [Ascend950MoeReady](ascend950_moe_ready.md) | Calculate aligned sizes and offsets for Dispatch and SwiGLU progress counters. |
| [Ascend950MoeUb](ascend950_moe_ub.md) | Check whether input quantization, token dispatch or token reordering exceeds the UB capacity of one AIV. |
| [CopyDirect / CopyTransport](remote_copy_type.md) | `Put` writes to a peer and `Get` reads from it. `CopyTransport` selects MTE, UDMA or RDMA. |
