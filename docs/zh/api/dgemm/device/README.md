# Device 启动

[English](../../../../en/api/dgemm/device/README.md)

> [API 清单](#api-清单) · [API 拆解](#api-拆解) · [代码位置](../../../../../include/catccos/dgemm/device) · [CATCCOS API 列表](../../README.md) · [算子样例](../../../operators.md)

将 Host 参数转换为设备参数，查询工作区大小并在指定流上启动 Kernel。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [DeviceDGemm](device_dgemm.md) | 查询工作区大小，转换运行参数，并在指定流上启动内核。 |
| [KernelAdapter](kernel_adapter.md) | 将已转换的参数传给设备算子，并按配置挂接计时区。 |

## API 拆解

命名空间为 `Catccos::DGemm::Device`。用 `DeviceDGemm<DGemmKernel>` 包装已选定的 Kernel。Host 准备好输入和工作区后，先初始化，再提交到指定流。

| 核心成员 | 功能 |
| --- | --- |
| [`GetWorkspaceSize(args)`](device_dgemm.md#接口索引) | 调用 Kernel 的同名方法，返回所需工作区字节数。该接口只查询大小，内存由调用方分配。 |
| [`Initialize(args, workspace)`](device_dgemm.md#接口索引) | 调用 Kernel 的 `ToUnderlyingArguments`，将形状、地址和工作区转换成设备参数并保存在启动器中。 |
| [`params()`](device_dgemm.md#接口索引) | 返回已保存的 `Params` 的只读引用，可在启动前核对参数。 |
| [`Run(stream, blockDim, fftsAddr)`](device_dgemm.md#接口索引) | 按 `blockDim` 在指定流上启动 Kernel，等待该流执行完成后返回状态。[`operator()`](device_dgemm.md#接口索引) 调用同一个 `Run`。 |
| [`KernelAdapter<Operator>`](kernel_adapter.md#接口说明) | 设备入口用 `Params` 调用 `Operator::operator()`。`fftsAddr` 非零时，启动器选择先设置跨核同步基址的重载。 |
| [`ExportTimerCsv()`](device_dgemm.md#接口索引) | 启用 `ENABLE_TIMER` 时，`Run` 在流同步后调用它，导出本卡的耗时和时间线。 |
