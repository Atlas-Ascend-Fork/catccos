# HierarchicalBarrier

[English](../../../../en/api/comm/kernel/ascend950_hierarchical_barrier.md)

> [代码位置](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品 平台的通用 Kernel 层实现，用于分层通信的全卡同步。每卡的 AIV 0 按 1、2、4 等逐轮翻倍的距离交换到达标记。例如，4 卡时第一轮确认本卡和前一张卡到达，第二轮再确认另外两张卡到达。

## 类模板概述

[`HierarchicalBarrier`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L25) 是普通类，无显式基类。其内部结构体 `Params` 公开继承 `Arguments`，新增 `ptrWorkspace`。成员函数模板 [`operator()`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L65) 的 AIC 特化为空，AIV 特化只使用 0 号核。

```cpp
namespace Catccos::Comm::Kernel {

class HierarchicalBarrier {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(const Params& params);
};

} // namespace Catccos::Comm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L63)。工作区由调用方提供，使用 `GetWorkspaceSize` 确定容量。

#### Host · [`Arguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L31)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `groupSize` | `uint32_t` | 按 `rankIdx / groupSize` 确定通信组。组内使用 UDMA，跨组使用 RDMA，分组须与设备实际可达的通信域一致。 |
| `epoch` | `uint32_t` | 各卡使用相同的正整数。复用工作区时逐次递增，等待条件为接收值大于或等于本次编号。 |

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_barrier.hpp#L38)

继承 `Arguments` 的全部字段，另含对齐后的工作区地址。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrWorkspace` | `__gm__ uint32_t* = nullptr` | 按槽大小对齐的同步标记区首地址，由传入的 workspace 对齐得到。 |

## 调用示例

在单个 MIX 块中执行。`params` 是已准备好的 `HierarchicalBarrier::Params`。

```cpp
// 在数据通信结束后，用本次 epoch 交换各卡的到达标记。
using Kernel = Catccos::Comm::Kernel::HierarchicalBarrier;

Kernel op;
op(params);
```

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h#L58)
- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README.md) · [`ascend950_hierarchical_alltoall_device.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_device.h#L62)
- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README.md) · [`main.cpp`](../../../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L105)

## 约束说明

- 先完成本卡数据 Kernel 和所有 QP 操作，再启动一个 MIX 块。相同工作区或 QP 上的两次同步不能重叠。
- `groupSize` 须大于 0，组内卡之间须能通过 UDMA 通信。所有卡使用同一个正整数 `epoch`，复用工作区时递增。
