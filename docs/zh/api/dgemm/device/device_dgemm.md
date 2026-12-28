# DeviceDGemm

[English](../../../../en/api/dgemm/device/device_dgemm.md)

> [代码位置](../../../../../include/catccos/dgemm/device/device_dgemm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

在 Host 组织参数、查询工作区并启动内核。

适用算子　AllGather MatMul、QuantMatmul AllToAll 等　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`DeviceDGemm`](#devicedgemm) | 在 Host 侧把算子实参转换成设备参数并启动指定的融合内核。 |
| [`DeviceDGemm::params()`](#devicedgemmparams) | 只读访问上次初始化保存的设备参数。 |
| [`DeviceDGemm::GetWorkspaceSize`](#devicedgemmgetworkspacesize) | 在分配内存前查询内核所需的工作区字节数。 |
| [`DeviceDGemm::Initialize`](#devicedgemminitialize) | 转换并缓存本次启动需要的 Params。 |
| [`DeviceDGemm::ExportTimerCsv`](#devicedgemmexporttimercsv) | 将本卡的计时结果和时间线导出为 CSV。 |
| [`DeviceDGemm::Run`](#devicedgemmrun) | 启动设备内核并等待当前流完成。 |
| [`DeviceDGemm::operator()`](#devicedgemmoperator) | 使用函数调用语法执行 Run，参数及同步行为相同。 |

## `DeviceDGemm`

**源码** [`device_dgemm.hpp` L25](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L25) · [L38](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L38) · [L39](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L39) · [L40](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L40) · [L41](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L41) · [L47](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L47) · [L64](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L64) · 类模板 · `Catccos::DGemm::Device`

### 功能说明

在 Host 侧把算子实参转换成设备参数并启动指定的融合内核。

**继承关系** 类模板，无显式基类。`DGemmKernel` 提供参数类型、工作区查询和执行入口。

### 函数原型

```cpp
template <class DGemmKernel>
class DeviceDGemm {
public:
    // 创建空对象，启动前调用 Initialize。
    DeviceDGemm();
    // 禁止拷贝构造。
    DeviceDGemm(const DeviceDGemm&) = delete;
    // 禁止拷贝赋值。
    DeviceDGemm& operator=(const DeviceDGemm&) = delete;
    // 从 other 接管内核参数与计时缓冲区。
    DeviceDGemm(DeviceDGemm&& other);
    // 释放当前计时区后接管 other 的资源，返回当前对象的引用。
    DeviceDGemm& operator=(DeviceDGemm&& other);
    // 释放内部计时缓冲区，工作区仍由调用者管理。
    ~DeviceDGemm();
};
```

### 参数说明

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `DGemmKernel` | `class` | 内核类型，需定义 Arguments、Params、GetWorkspaceSize 和 ToUnderlyingArguments，且能被 KernelAdapter 启动。 |

**移动构造与赋值参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `other` | `DeviceDGemm&&` | 被移动的原对象。接管其参数与计时区后，原对象不再持有计时区。 |

### 输出 持有内核 Params 的对象。Run 在指定流上执行内核，结果写回算子指定的输出地址

### 约束说明

对象可移动，禁止拷贝。调用 `Run` 前须完成 `Initialize`。

### 调用示例

**MatMul Dequant ReduceScatter** · Host 准备工作区并启动融合内核

主机在构造好 args 后查询临时结果所需空间，分配设备内存，再把地址交给内核。执行结束后由调用方释放工作区。

```cpp
// DeviceOp 是当前算子配置选定的 DeviceDGemm<Kernel>。
size_t bytes = DeviceOp::GetWorkspaceSize(args);
uint8_t* workspace = nullptr;
if (bytes > 0) {
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&workspace), bytes,
                          ACL_MEM_MALLOC_HUGE_FIRST));
}

// 将工作区地址写入实参，转换为设备参数，再在指定流上执行。
args.ptrWorkspace = workspace;
DeviceOp deviceOp;
deviceOp.Initialize(args, workspace);
deviceOp.Run(stream, blockNum, fftsAddr);  // 等流执行完，随后可读取输出。

if (workspace != nullptr) {
    ACL_CHECK(aclrtFree(workspace));
}
```

**源码位置** [工作区分配与启动 L177](../../../../../examples/matmul_dequant_reduce_scatter_write/main.cpp#L177) · [设备类型 L115](../../../../../examples/matmul_dequant_reduce_scatter_write/matmul_dequant_reduce_scatter_write_device.h#L115)

**相关接口** [`DeviceDGemm::GetWorkspaceSize`](#devicedgemmgetworkspacesize)、[`DeviceDGemm::Initialize`](#devicedgemminitialize)、[`DeviceDGemm::Run`](#devicedgemmrun)

## `DeviceDGemm::params()`

**源码** [`device_dgemm.hpp` L73](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L73) · Host 成员函数 · `Catccos::DGemm::Device`

### 功能说明

只读访问上次初始化保存的设备参数。

### 函数原型

```cpp
Params const& params() const;
```

### 参数说明

无显式参数，先调用 Initialize。

### 输出 Params const&，指向当前对象持有的 DGemmKernel::Params。对象销毁后不能再使用该引用

### 约束说明

仅在对象存活期间使用返回的引用。初始化后再读取执行参数。

### 调用示例

```cpp
// 检查即将提交给 Kernel 的参数，不复制工作区。
auto const& params = deviceOp.params();
```

**相关接口** [`DeviceDGemm::Initialize`](#devicedgemminitialize)

## `DeviceDGemm::GetWorkspaceSize`

**源码** [`device_dgemm.hpp` L75](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L75) · Host 静态函数 · `Catccos::DGemm::Device`

### 功能说明

在分配内存前查询内核所需的工作区字节数。

### 函数原型

```cpp
static size_t GetWorkspaceSize(Arguments const& args);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `args` | `Arguments const&` | 输入 | 内核的 Host 实参。Arguments 是 DGemmKernel::Arguments 的别名。 |

### 输出 size_t。返回 DGemmKernel::GetWorkspaceSize(args) 的结果，只计算大小，不分配内存

### 约束说明

查询和初始化须使用同一份问题形状与配置。返回值以字节为单位。若算子另行分配对称区，返回 0 也可能需要通信内存，见 [QuantMatmul + AllToAll](../kernel/ascend950_quant_matmul_alltoall.md#约束说明)。

### 调用示例

```cpp
// Host 分配临时区前，按本次输入形状查询所需容量。
size_t bytes = DeviceOp::GetWorkspaceSize(args);
```

**相关接口** [`DeviceDGemm::Initialize`](#devicedgemminitialize)

## `DeviceDGemm::Initialize`

**源码** [`device_dgemm.hpp` L77](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L77) · Host 成员函数 · `Catccos::DGemm::Device`

### 功能说明

转换并缓存本次启动需要的 Params。

### 函数原型

```cpp
Catlass::Status Initialize(Arguments const& args, uint8_t* workspace = nullptr);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `args` | `Arguments const&` | 输入 | 内核的 Host 实参。Arguments 是 DGemmKernel::Arguments 的别名。 |
| `workspace` | `uint8_t*，默认 nullptr` | 读写 | 传给内核的工作区基址，仅在内核允许时传空指针。由调用方分配并保持到执行结束。 |

### 输出 返回 Catlass::Status::kSuccess。通过 ToUnderlyingArguments 转换并保存参数，下一步调用 Run 启动

### 约束说明

若查询结果非零，`workspace` 必须指向足够大的设备内存，且持续有效到执行结束。

### 调用示例

```cpp
// 把 Host 参数和已分配的工作区转换为设备参数。
auto status = deviceOp.Initialize(args, workspace);
```

**相关接口** [`DeviceDGemm::params()`](#devicedgemmparams)、[`DeviceDGemm::Run`](#devicedgemmrun)

## `DeviceDGemm::ExportTimerCsv`

**源码** [`device_dgemm.hpp` L83](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L83) · Host 成员函数 · `Catccos::DGemm::Device`

### 功能说明

将本卡的计时结果和时间线导出为 CSV。

### 函数原型

```cpp
void ExportTimerCsv();
```

### 参数说明

无显式参数，读取内部计时缓冲区和本卡编号。

### 输出 void。启用 ENABLE_TIMER 且有有效数据时，生成 `output_timer/timer_rank_<rank>.csv` 和 `output_timer/data/timer_rank_<rank>_timeline.csv`。未启用时无操作

### 约束说明

启用计时后 Run 自动调用本接口。若写文件失败，错误打印到标准错误流。

### 调用示例

```cpp
// 开启 ENABLE_TIMER 后，可显式导出已有计时结果。
deviceOp.ExportTimerCsv();
```

**相关接口** [`DeviceDGemm::Run`](#devicedgemmrun)

## `DeviceDGemm::Run`

**源码** [`device_dgemm.hpp` L116](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L116) · Host 成员函数 · `Catccos::DGemm::Device`

### 功能说明

启动设备内核并等待当前流完成。

### 函数原型

```cpp
inline Catlass::Status Run(
    aclrtStream stream,
    uint32_t blockDim,
    uint64_t fftsAddr);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `stream` | `aclrtStream` | 输入 | 有效的 ACL 运行时流，提交后调用 aclrtSynchronizeStream 等待。 |
| `blockDim` | `uint32_t` | 输入 | 启动时传给 KernelAdapter 的逻辑块数，应与内核的分核策略一致。 |
| `fftsAddr` | `uint64_t` | 输入 | FFTS 地址。为 0 时使用不带该地址的启动形式，非 0 时将地址一并传给内核。 |

### 输出 流同步成功后返回 Catlass::Status::kSuccess。结果保存在 Params 包含的输出缓冲区中

### 约束说明

调用会等待该流上已经提交的操作。启用 ENABLE_TIMER 时还会准备计时缓冲区并导出结果。

### 调用示例

```cpp
// 在指定流上执行已初始化的融合算子，等待计算完成。
auto status = deviceOp.Run(stream, blockNum, fftsAddr);
```

**相关接口** [`DeviceDGemm::Initialize`](#devicedgemminitialize)、[`DeviceDGemm::ExportTimerCsv`](#devicedgemmexporttimercsv)、[`DeviceDGemm::operator()`](#devicedgemmoperator)

## `DeviceDGemm::operator()`

**源码** [`device_dgemm.hpp` L149](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L149) · Host 成员函数 · `Catccos::DGemm::Device`

### 功能说明

使用函数调用语法执行 Run，参数及同步行为相同。

### 函数原型

```cpp
inline Catlass::Status operator()(
    aclrtStream stream,
    uint32_t blockDim,
    uint64_t fftsAddr);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `stream` | `aclrtStream` | 输入 | 有效的 ACL 运行时流，提交后调用 aclrtSynchronizeStream 等待。 |
| `blockDim` | `uint32_t` | 输入 | 启动时传给 KernelAdapter 的逻辑块数，应与内核的分核策略一致。 |
| `fftsAddr` | `uint64_t` | 输入 | FFTS 地址。为 0 时使用不带该地址的启动形式，非 0 时将地址一并传给内核。 |

### 输出 流同步成功后返回 Catlass::Status::kSuccess。结果保存在 Params 包含的输出缓冲区中

### 约束说明

与 `Run` 共用启动流程，调用前须完成初始化并保证执行流有效。

### 调用示例

**QuantMatmul AllToAll** · Host 在 RunQuantA2A 中下发内核

该算子源码显式调用 Run。下面给出等价写法，两种方式选一种即可，连续调用会执行两次内核。

```cpp
// args 已包含输入、输出和对称区地址。Initialize 只准备参数。
DeviceOp deviceOp;
deviceOp.Initialize(args);

// 函数调用语法进入 operator()，内部转调 Run 并返回执行状态。
auto status = deviceOp(stream, blockNum, shmemx_get_ffts_config());
```

**源码位置** [算子启动处 L331](../../../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L331) · [转调 Run L151](../../../../../include/catccos/dgemm/device/device_dgemm.hpp#L151)

**相关接口** [`DeviceDGemm::Run`](#devicedgemmrun)

## 样例与源码

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_shmem`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/allgather_matmul_device.h)

更多调用场景见[算子清单](../../../operators.md)。
