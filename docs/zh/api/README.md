# CATCCOS API 列表

[English](../../en/api/README.md)

按组件分类查找 `include/catccos` 下的接口。`DeviceDGemm` 在 Host 侧包装融合 Kernel，Kernel 组合计算 Block、通信 Block、计算与通信调度器，以及可选的后处理 Block。通信后端由 `Arch` 组件提供。首次组装算子可先看[模板选择指南](../design/template_selection.md)。

| 组件分类 | 描述 |
| --- | --- |
| [dgemm/device](dgemm/device/README.md) | 将 Host 参数转换为设备参数，查询工作区大小并在指定流上启动 Kernel。 |
| [dgemm/kernel](dgemm/kernel/README.md) | 按计算与通信的先后顺序，选择矩阵乘与集合通信的融合实现。 |
| [dgemm/block](dgemm/block/README.md) | 选择矩阵乘策略，按矩阵形状或各专家的 Token 数分块，调度计算和写回。 |
| [dgemm/tile](dgemm/tile/README.md) | 为矩阵 A、B 选择 GM 到 L1 的搬运方式和 NZ 补齐布局。 |
| [comm/kernel](comm/kernel/README.md) | 执行分层 AllToAll、全卡同步、量化通信或 Token 分发。 |
| [comm/block](comm/block/README.md) | 选择搬运策略，为各核分配对端和数据块，调度块内搬运。 |
| [comm/tile](comm/tile/README.md) | 读写单个数据块，发送就绪标记或等待对端进度。 |
| [epilogue/block](epilogue/block/README.md) | 选择后处理策略，执行量化、反量化或 SwiGLU 激活。 |
| [arch](arch/README.md) | 使用 SHMEM、HCCL 或 HCOMM 后端，获取通信区地址并处理跨卡同步。 |
| [layout](layout/README.md) | 把行、列和卡号转换为分布式矩阵中的元素偏移。 |
| [detail](detail/README.md) | 定义传输方向和链路类型，计算专家算子的工作区与 UB 用量。 |
| [catccos](README.md) | 构造分布式坐标，计算步长、容量和补齐后的矩阵布局。 |
