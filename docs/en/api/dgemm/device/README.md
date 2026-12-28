# Device launch

[简体中文](../../../../zh/api/dgemm/device/README.md)

> [API List](#api-list) · [API Breakdown](#api-breakdown) · [Source](../../../../../include/catccos/dgemm/device) · [CATCCOS API List](../../README.md) · [Operator examples](../../../operators.md)

Convert host arguments to device parameters, query workspace size and launch a kernel on a stream.

## API List

| Component | Description |
| --- | --- |
| [DeviceDGemm](device_dgemm.md) | Query workspace size, convert arguments and launch the kernel on a stream. |
| [KernelAdapter](kernel_adapter.md) | Pass converted parameters to the device operator and attach the timing buffer when enabled. |

## API Breakdown

In `Catccos::DGemm::Device`, wrap the selected kernel with `DeviceDGemm<DGemmKernel>`. Prepare inputs and workspace on the host, initialize the wrapper, then submit to a stream.

| Key member | Purpose |
| --- | --- |
| [`GetWorkspaceSize(args)`](device_dgemm.md#api-index) | Call the kernel's method of the same name to get the required bytes. The caller allocates the workspace. |
| [`Initialize(args, workspace)`](device_dgemm.md#api-index) | Call the kernel's `ToUnderlyingArguments` to convert shapes, addresses and workspace into device parameters stored by the launcher. |
| [`params()`](device_dgemm.md#api-index) | Return a read-only reference to the saved `Params` for inspection before launch. |
| [`Run(stream, blockDim, fftsAddr)`](device_dgemm.md#api-index) | Launch the kernel with `blockDim` on the specified stream and wait for the stream to finish. [`operator()`](device_dgemm.md#api-index) calls the same `Run` method. |
| [`KernelAdapter<Operator>`](kernel_adapter.md#api-reference) | The device entry calls `Operator::operator()` with `Params`. For a nonzero `fftsAddr`, the launcher selects the overload that sets the cross-core synchronization base first. |
| [`ExportTimerCsv()`](device_dgemm.md#api-index) | When `ENABLE_TIMER` is enabled, `Run` calls this method after stream synchronization to export local timings and a timeline. |
