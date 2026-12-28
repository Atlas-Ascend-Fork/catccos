# 通信类型与专家工作区

[English](../../../en/api/detail/README.md)

> [代码位置](../../../../include/catccos/detail) · [CATCCOS API 列表](../README.md) · [算子样例](../../operators.md)

搬运枚举位于 `Catccos::detail`，专家算子的工作区和核内缓冲区（UB）计算接口位于 `Catccos::Detail`。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [Ascend950MoeReady](ascend950_moe_ready.md) | 计算 Dispatch 与 SwiGLU 进度区的对齐大小和偏移。 |
| [Ascend950MoeUb](ascend950_moe_ub.md) | 分别检查输入量化、分发和还原 Token 顺序所需的 UB 是否超过单个 AIV 的容量。 |
| [CopyDirect / CopyTransport](remote_copy_type.md) | `Put` 写入对端，`Get` 从对端读回。`CopyTransport` 指定 MTE、UDMA 或 RDMA。 |
