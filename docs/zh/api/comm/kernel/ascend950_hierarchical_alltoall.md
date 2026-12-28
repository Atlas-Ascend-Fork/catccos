# HierarchicalAllToAll

[English](../../../../en/api/comm/kernel/ascend950_hierarchical_alltoall.md)

> [代码位置](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

分层 AllToAll 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。按目标卡拆分输入，分别交换主数据及其 MX 缩放因子。每卡按来源卡号接收，本卡走 MTE，组内其他卡走 UDMA，跨组走 RDMA。

## 类模板概述

[`HierarchicalAllToAll`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L32) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L116) 的 AIV 特化负责传输及汇总就绪标记，AIC 特化仅由 0 号核等待汇总结果。

```cpp
namespace Catccos::Comm::Kernel {

template <class BlockComm_, class BlockCommScale_, class BlockCommScheduler_>
class HierarchicalAllToAll {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::Comm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockComm_` | `class` | 搬运每个对端的主数据，选择本卡 MTE、同机 UDMA 或跨机 RDMA。 |
| `BlockCommScale_` | `class` | 专门搬运缩放因子的通信块，与主数据使用各自的布局。 |
| `BlockCommScheduler_` | `class` | 为各核选择对端卡和通信方式，并计算当前搬运块的坐标。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L108)。工作区由调用方提供，使用 `GetWorkspaceSize` 确定容量。

#### Host · [`Arguments`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L49)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `m` | `uint32_t` | 本卡发给每个对端的数据矩阵行数。 |
| `n` | `uint32_t` | 本卡发给每个对端的数据矩阵列数。传输 MX 缩放因子时应为 32 的倍数。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ptrInput` | `GM_ADDR` | 按目标卡存放的发送数据基址，每卡对应 m × n 个元素。 |
| `ptrOutput` | `GM_ADDR` | 按来源卡存放的接收数据基址，每个来源对应 m × n 个元素。 |
| `qpNum` | `uint32_t = 1` | 每个网络对端使用的 QP 数，可取 1、2 或 4，需与 SHMEM 初始化配置一致。 |
| `ptrInputScale` | `GM_ADDR` | 按对端排列的输入缩放因子地址，每行含 n / 32 个值。 |
| `ptrOutputScale` | `GM_ADDR` | 按来源卡排列的缩放因子接收地址，与主数据分片一一对应。 |
| `epoch` | `uint32_t = 1` | 各卡本次使用相同的正整数。复用工作区时递增，避免把上一批的标记当作本次完成。 |

#### Device · [`Params`](../../../../../include/catccos/comm/kernel/ascend950_hierarchical_alltoall.hpp#L62)

与上表同名、同类型的字段沿用相同含义，包括 `m`、`n`、`rankIdx`、`rankSize`、`qpNum`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrInput` | `__gm__ Element*` | 按目标卡存放的发送数据基址，每卡对应 m × n 个元素。 |
| `ptrOutput` | `__gm__ Element*` | 按来源卡存放的接收数据基址，每个来源对应 m × n 个元素。 |
| `peerStrideBytes` | `uint64_t` | 每个对端主数据在缓冲区中占用的字节数，按 32 字节向上对齐。 |
| `scaleN` | `uint32_t` | 每行缩放因子数量，等于 n / 32。 |
| `ptrInputScale` | `__gm__ ElementScale*` | 按对端排列的输入缩放因子地址，每行含 n / 32 个值。 |
| `ptrOutputScale` | `__gm__ ElementScale*` | 按来源卡排列的缩放因子接收地址，与主数据分片一一对应。 |
| `scalePeerStrideBytes` | `uint64_t` | 每个对端的缩放因子占用的字节数，按 32 字节向上对齐。 |
| `ptrWorkspace` | `GM_ADDR` | 各卡预先分配的对称工作区，首次使用前清零。按来源记录完成标记并汇总本卡接收状态。 |
| `epoch` | `uint32_t` | 各卡本次使用相同的正整数。复用工作区时递增，避免把上一批的标记当作本次完成。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// AIV 分别发送数据和缩放因子，AIC 0 等待本卡接收完成。
using Kernel = Catccos::Comm::Kernel::HierarchicalAllToAll<
    BlockComm, BlockCommScale, BlockCommScheduler>;

Kernel op;
op(params);
```

- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README.md) · [`ascend950_hierarchical_alltoall_device.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_device.h#L60)

直接依赖　[分层完成通知](../tile/tile_hierarchical_ready.md)

## 约束说明

- `m`、`n` 均须为正，`n` 是 32 的倍数。主数据与缩放因子按各自的 32 字节对齐步长划分对端区域。
- 每个对端分配一个 AIV，启动的 AIV 数至少为 RankSize。`qpNum` 须与 SHMEM 初始化配置一致。
- 各卡首次使用前清零对称工作区，同一次调用使用相同的 `epoch`，复用工作区时递增。
