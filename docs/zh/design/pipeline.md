# 双缓冲流水

[English](../../en/design/pipeline.md)

[通算融合设计](README.md) · [同步机制](synchronization.md)

双缓冲给生产者和消费者各留一个可以同时使用的槽。第 `r` 轮用 `r % 2` 选择槽号。第 2 轮要重新写槽 0，必须先确认第 0 轮的读取已经完成。

![AIC 写槽与 AIV 发送交替进行，两轮后复用同一槽](../images/pipeline.svg)

首图以先算后发的 `QuantMatmul + AllToAll` 为例，AIC 将结果写入发送槽，AIV 读取发送槽并发往对端。第 1 节的 `AllGather + MatMul` 属于先收后算，AIV 将数据写入接收槽，AIC 读取接收槽完成计算。两类流水都按隔轮复用槽位。下图中的行号、列号和轮次均从 0 开始。`[a, b)` 包含 a，不包含 b。颜色表示来源卡，格子高度只表示分段。

## 1 AllGather + MatMul

[运行样例](../../../examples/allgather_matmul/README.md) · [Kernel 参数](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) · [源码](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp)

两张卡各持有 `Aᵢ [1024, 256]` 和 `Bᵢ [256, 1024]`。卡 0 需要用本卡的 B₀ 分别乘两份 A，最后得到 `C₀ [2048, 1024]`。AIV 向对端写入本卡的 A，AIC 读取本卡或已接收的 A。

![卡 0 先处理本卡输入，再处理三轮聚集的远端输入](../images/allgather_matmul.svg)

本例 `M0 = 128`，`commInterval = 3`，每轮最多聚集 384 行。`M0` 表示 L1 Tile Shape 的 M 维行数。环境变量 `QMMA_OPT_COMM_INTERVAL=2` 用于显式指定 QuantMatmul + AllToAll 样例的 `commInterval=2`。卡 0 的 AIC 可以先处理本卡的 1024 行，同时 AIV 搬运远端需要的数据。表中列出卡 0 收到的 A₁ 如何生成 C₀ 的后半部分。

| 轮次 | 接收槽 | A₁ 的行 | C₀ 写入行 |
| --- | --- | --- | --- |
| 0 | 0 | `[0, 384)` | `[1024, 1408)` |
| 1 | 1 | `[384, 768)` | `[1408, 1792)` |
| 2 | 0 | `[768, 1024)` | `[1792, 2048)` |

AIV 在复用槽前等 `flagAicFinishStore`，跨卡会合后再写入。`flagAivFinishCompute` 和 `flagAicFinishStore` 沿用了 CATLASS 的历史命名。在本算子中，前者表示 AIV 已完成本轮跨卡搬运并会合，后者表示 AIC 已消费完该接收槽。

## 2 QuantMatmul + AllToAll

[运行样例](../../../examples/ascend950_quant_matmul_alltoall/README.md) · [Kernel 参数](../api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) · [源码](../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp)

两张卡各计算 `[769, 256] × [256, 1024]`。每份乘积的左 512 列属于卡 0，右 512 列属于卡 1。每卡接收两个来源各 769 行，最终 `Y [1538, 512]`。

![两卡分别计算 A 的四段行块，再按目标列切分并沿行写入 Y](../images/quant_matmul_alltoall.svg)

为了展示尾块，选 MXFP8 并显式设置 `QMMA_OPT_COMM_INTERVAL=2`。`M0 = 128` 时，每轮最多处理 256 行。默认运行由 Host 根据 M 选择轮间隔。

| 轮次 | 发送槽 | Aᵢ 的行 | 来自卡 0 的 Y 行 | 来自卡 1 的 Y 行 |
| --- | --- | --- | --- | --- |
| 0 | 0 | `[0, 256)` | `[0, 256)` | `[769, 1025)` |
| 1 | 1 | `[256, 512)` | `[256, 512)` | `[1025, 1281)` |
| 2 | 0 | `[512, 768)` | `[512, 768)` | `[1281, 1537)` |
| 3 | 1 | `[768, 769)` | `[768, 769)` | `[1537, 1538)` |

AIC 将本卡分片直接写入 Y，将远端分片写入发送槽。负责某个对端的 AIV 等该分片就绪即可发送。两轮后复用的是发送槽，最终的 Y 仍保留全部结果。

## 3 选择缓冲区

| 算子 | 谁写槽 | 谁读槽 | 可复用条件 |
| --- | --- | --- | --- |
| AllGather + MatMul | 发送卡的 AIV | 接收卡的 AIC | 本卡 AIC 已读完，且写入前各卡已会合。 |
| QuantMatmul + AllToAll | 本卡 AIC | 本卡 AIV 发起的通信 | 对应队列不再读取该槽，本卡 AIV 会合并发布释放信号。 |

这里的两个槽位于设备全局内存。`UB_STAGES` 控制的是核内 UB 缓冲，二者可以分别配置。
