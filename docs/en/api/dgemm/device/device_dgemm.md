# DeviceDGemm

[简体中文](../../../../zh/api/dgemm/device/device_dgemm.md)

> [Source](../../../../../include/catccos/dgemm/device/device_dgemm.hpp) · [Component index](README.md) · [CATCCOS API List](../../README.md)

## Overview

Prepare host arguments, query workspace size and launch the kernel.

**Operators** AllGather MatMul, QuantMatmul AllToAll and others · **Model** General

## API Index

| API | Description |
| --- | --- |
| [`DeviceDGemm`](#devicedgemm) | Convert host arguments to device parameters and launch the selected fused kernel. |
| [`DeviceDGemm::params()`](#devicedgemmparams) | Read the device parameters saved by the last initialization. |
| [`DeviceDGemm::GetWorkspaceSize`](#devicedgemmgetworkspacesize) | Query the required workspace size in bytes before allocating memory. |
| [`DeviceDGemm::Initialize`](#devicedgemminitialize) | Convert and cache Params for the launch. |
| [`DeviceDGemm::ExportTimerCsv`](#devicedgemmexporttimercsv) | Export local timing data and a timeline to CSV. |
| [`DeviceDGemm::Run`](#devicedgemmrun) | Launch the device kernel and wait for the current stream to finish. |
| [`DeviceDGemm::operator()`](#devicedgemmoperator) | Use function-call syntax to invoke Run with identical arguments and synchronization. |

## `DeviceDGemm`

**Source** [`device_dgemm.hpp` L25](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L25) · [L38](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L38) · [L39](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L39) · [L40](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L40) · [L41](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L41) · [L47](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L47) · [L64](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L64) · Class template · `Catccos::DGemm::Device`

### Description

Convert host arguments to device parameters and launch the selected fused kernel.

**Inheritance** Class template with no explicit base. `DGemmKernel` supplies the argument types, workspace query and execution entry.

### Declaration

```cpp
template <class DGemmKernel>
class DeviceDGemm {
public:
    // Construct an empty object. Call Initialize before launching.
    DeviceDGemm();
    // Copy construction is disabled.
    DeviceDGemm(const DeviceDGemm&) = delete;
    // Copy assignment is disabled.
    DeviceDGemm& operator=(const DeviceDGemm&) = delete;
    // Take ownership of the kernel parameters and timing buffer from other.
    DeviceDGemm(DeviceDGemm&& other);
    // Release the current timing buffer, take ownership of the resources from other and return a reference to this object.
    DeviceDGemm& operator=(DeviceDGemm&& other);
    // Release the internal timing buffer. The caller retains the workspace.
    ~DeviceDGemm();
};
```

### Parameters

**Template Parameters**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `DGemmKernel` | `class` | Kernel type defining Arguments, Params, GetWorkspaceSize and ToUnderlyingArguments. KernelAdapter must be able to launch it. |

**Move constructor and assignment argument**

| Name | Type | Meaning and values |
| --- | --- | --- |
| `other` | `DeviceDGemm&&` | Source object. It no longer owns the timing buffer after the move. |

### Output Object holding kernel Params. Run executes on the specified stream and writes to the operator's output addresses

### Constraints

The object supports moves only. Call `Initialize` before `Run`.

### Example

**MatMul Dequant ReduceScatter** · Prepare workspace and launch a fused kernel on the host

After constructing args, query temporary storage, allocate device memory and pass its address to the kernel. Free the workspace after execution.

```cpp
// DeviceOp is the DeviceDGemm<Kernel> selected for this operator.
size_t bytes = DeviceOp::GetWorkspaceSize(args);
uint8_t* workspace = nullptr;
if (bytes > 0) {
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&workspace), bytes,
                          ACL_MEM_MALLOC_HUGE_FIRST));
}

// Pass the workspace, convert the arguments and execute on the specified stream.
args.ptrWorkspace = workspace;
DeviceOp deviceOp;
deviceOp.Initialize(args, workspace);
deviceOp.Run(stream, blockNum, fftsAddr);  // Read the output after the stream finishes.

if (workspace != nullptr) {
    ACL_CHECK(aclrtFree(workspace));
}
```

**Source locations** [Workspace allocation and launch at L177](../../../../../examples/matmul_dequant_reduce_scatter_write/main.cpp#L177) · [Device type at L115](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L115)

**Related APIs** [`DeviceDGemm::GetWorkspaceSize`](#devicedgemmgetworkspacesize), [`DeviceDGemm::Initialize`](#devicedgemminitialize), [`DeviceDGemm::Run`](#devicedgemmrun)

## `DeviceDGemm::params()`

**Source** [`device_dgemm.hpp` L73](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L73) · Host member function · `Catccos::DGemm::Device`

### Description

Read the device parameters saved by the last initialization.

### Declaration

```cpp
Params const& params() const;
```

### Parameters

No explicit arguments. Call Initialize first.

### Output Params const& referring to DGemmKernel::Params stored by this object. The reference expires when the object is destroyed

### Constraints

Read the parameters after initialization and use the reference only during the object's lifetime.

### Example

```cpp
// Check the parameters before launch without copying the workspace.
auto const& params = deviceOp.params();
```

**Related APIs** [`DeviceDGemm::Initialize`](#devicedgemminitialize)

## `DeviceDGemm::GetWorkspaceSize`

**Source** [`device_dgemm.hpp` L75](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L75) · Static host function · `Catccos::DGemm::Device`

### Description

Query the required workspace size in bytes before allocating memory.

### Declaration

```cpp
static size_t GetWorkspaceSize(Arguments const& args);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `args` | `Arguments const&` | Input | Host arguments. Arguments aliases DGemmKernel::Arguments. |

### Output size_t. Returns DGemmKernel::GetWorkspaceSize(args) without allocating memory

### Constraints

Use the same shape and configuration for the query and initialization. The result is in bytes. A kernel with a separate symmetric buffer may still need communication memory if the query returns 0. See [QuantMatmul + AllToAll](../kernel/ascend950_quant_matmul_alltoall.md#constraints).

### Example

```cpp
// Query the size for the current input before allocating temporary storage.
size_t bytes = DeviceOp::GetWorkspaceSize(args);
```

**Related APIs** [`DeviceDGemm::Initialize`](#devicedgemminitialize)

## `DeviceDGemm::Initialize`

**Source** [`device_dgemm.hpp` L77](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L77) · Host member function · `Catccos::DGemm::Device`

### Description

Convert and cache Params for the launch.

### Declaration

```cpp
Catlass::Status Initialize(Arguments const& args, uint8_t* workspace = nullptr);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `args` | `Arguments const&` | Input | Host arguments. Arguments aliases DGemmKernel::Arguments. |
| `workspace` | `uint8_t*`, default `nullptr` | In/out | Workspace base allocated by the caller. Keep it valid through execution. Pass null only if the kernel permits it. |

### Output Returns Catlass::Status::kSuccess after converting and saving arguments with ToUnderlyingArguments. Call Run to launch

### Constraints

For a nonzero query result, `workspace` must point to sufficient device memory and remain valid until execution completes.

### Example

```cpp
// Convert host arguments and the allocated workspace to device parameters.
auto status = deviceOp.Initialize(args, workspace);
```

**Related APIs** [`DeviceDGemm::params()`](#devicedgemmparams), [`DeviceDGemm::Run`](#devicedgemmrun)

## `DeviceDGemm::ExportTimerCsv`

**Source** [`device_dgemm.hpp` L83](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L83) · Host member function · `Catccos::DGemm::Device`

### Description

Export local timing data and a timeline to CSV.

### Declaration

```cpp
void ExportTimerCsv();
```

### Parameters

No explicit arguments. Reads the internal timing buffer and local rank ID.

### Output void. With ENABLE_TIMER and valid data, writes `output_timer/timer_rank_<rank>.csv` and `output_timer/data/timer_rank_<rank>_timeline.csv`. Otherwise has no effect

### Constraints

Run calls this method automatically when timing is enabled. File errors go to standard error.

### Example

```cpp
// Explicitly export existing timing results with ENABLE_TIMER enabled.
deviceOp.ExportTimerCsv();
```

**Related APIs** [`DeviceDGemm::Run`](#devicedgemmrun)

## `DeviceDGemm::Run`

**Source** [`device_dgemm.hpp` L116](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L116) · Host member function · `Catccos::DGemm::Device`

### Description

Launch the device kernel and wait for the current stream to finish.

### Declaration

```cpp
inline Catlass::Status Run(
    aclrtStream stream,
    uint32_t blockDim,
    uint64_t fftsAddr);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `stream` | `aclrtStream` | Input | Valid ACL runtime stream. The launcher waits with aclrtSynchronizeStream after submission. |
| `blockDim` | `uint32_t` | Input | Number of logical blocks passed to KernelAdapter. Match the kernel's core assignment. |
| `fftsAddr` | `uint64_t` | Input | FFTS address. Zero selects the launch without an address. Otherwise the launcher passes the address to the kernel. |

### Output Returns Catlass::Status::kSuccess after stream synchronization. Output buffers are specified in Params

### Constraints

Waits for work already submitted to the stream. With ENABLE_TIMER, also prepares the timing buffer and exports the results.

### Example

```cpp
// Execute an initialized fused operator on a stream and wait for completion.
auto status = deviceOp.Run(stream, blockNum, fftsAddr);
```

**Related APIs** [`DeviceDGemm::Initialize`](#devicedgemminitialize), [`DeviceDGemm::ExportTimerCsv`](#devicedgemmexporttimercsv), [`DeviceDGemm::operator()`](#devicedgemmoperator)

## `DeviceDGemm::operator()`

**Source** [`device_dgemm.hpp` L149](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L149) · Host member function · `Catccos::DGemm::Device`

### Description

Use function-call syntax to invoke Run with identical arguments and synchronization.

### Declaration

```cpp
inline Catlass::Status operator()(
    aclrtStream stream,
    uint32_t blockDim,
    uint64_t fftsAddr);
```

### Parameters

| Name | Type | Direction | Meaning |
| --- | --- | --- | --- |
| `stream` | `aclrtStream` | Input | Valid ACL runtime stream. The launcher waits with aclrtSynchronizeStream after submission. |
| `blockDim` | `uint32_t` | Input | Number of logical blocks passed to KernelAdapter. Match the kernel's core assignment. |
| `fftsAddr` | `uint64_t` | Input | FFTS address. Zero selects the launch without an address. Otherwise the launcher passes the address to the kernel. |

### Output Returns Catlass::Status::kSuccess after stream synchronization. Output buffers are specified in Params

### Constraints

Uses the same launch path as `Run`. Initialize first and supply a valid stream.

### Example

**QuantMatmul AllToAll** · Launch a kernel from RunQuantA2A on the host

The source calls Run explicitly. The equivalent form below launches the same kernel. Choose one form to avoid launching twice.

```cpp
// args contains the input, output and symmetric memory addresses. Initialize only prepares parameters.
DeviceOp deviceOp;
deviceOp.Initialize(args);

// Function-call syntax invokes operator(), which calls Run and returns its status.
auto status = deviceOp(stream, blockNum, shmemx_get_ffts_config());
```

**Source locations** [Operator launch at L331](../../../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L331) · [Call to Run at L151](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L151)

**Related APIs** [`DeviceDGemm::Run`](#devicedgemmrun)

## Examples and Source Code

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README_en.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README_en.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_shmem`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README_en.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/allgather_matmul_device.h)

For more examples, see the [operator list](../../../operators.md).
