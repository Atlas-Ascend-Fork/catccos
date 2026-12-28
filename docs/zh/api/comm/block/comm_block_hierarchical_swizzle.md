# HierarchicalCommSwizzle

[English](../../../../en/api/comm/block/comm_block_hierarchical_swizzle.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

通用 Block 层模板，为各通信核分配对端、通信链路和数据块。

适用算子　QuantMatmul AllToAll、分层 AllToAll　·　模型类型　通用

每个活跃 AIV 负责一张卡。本卡走 MTE，配置为同组的其他卡走 UDMA，跨组走 RDMA。用 `IsActiveCore()` 过滤空闲核后，先取对端和链路，再枚举本核的块。参见[通信分组](../../../design/transport.md)。

[查看分块走位图](../../../design/swizzle.md)

**继承关系** `HierarchicalCommSwizzle` 是类模板。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`HierarchicalCommSwizzle`](#hierarchicalcommswizzle) | 根据本卡编号和 AIV 核号选择目标卡、通信方式及该核的块数。 |
| [`IsValidProblem`](#isvalidproblem) | 检查总卡数在 1 到 CoreCount_ 之间且本卡编号有效。 |
| [`IsActiveCore`](#isactivecore) | 判断当前核是否分到了有效的对端卡。 |
| [`GetTransport`](#gettransport) | 返回当前核使用的 MTE、UDMA 或 RDMA。 |
| [`GetPeer`](#getpeer) | 返回当前核处理的对端卡号，数值等于传入的 AIV 核号。 |
| [`GetQpIndex`](#getqpindex) | 返回起始队列号 0。多个 QP 的数据切分由搬运层完成。 |
| [`GetCommBlockM`](#getcommblockm) | 返回本卡 MTE 每个通信块最多覆盖的行数。 |
| [`GetGroupSize`](#getgroupsize) | 返回分组大小，用于区分组内和组间通信。 |
| [`GetAicoreIdx`](#getaicoreidx) | 返回构造时传入的 AIV 核号。 |
| [`GetRealCore`](#getrealcore) | 返回模板指定的核数上限，空闲核也计入。 |
| [`GetCoreLoop`](#getcoreloop) | 返回本核在当前通信窗口的块数。网络路径有工作时为 1，空闲为 0。 |
| [`GetBlockCoord`](#getblockcoord) | 返回块编号对应的坐标，包含所在卡维度。 |
| [`IsValidBlock`](#isvalidblock) | 检查块属于当前对端、列号为 0 且行块号未越界。 |
| [`GetBlockOffsetInRank`](#getblockoffsetinrank) | 返回当前窗口内的元素偏移，列偏移为 0。无效块返回 `[UINT32_MAX, UINT32_MAX]`。 |
| [`GetActualBlockShape`](#getactualblockshape) | 返回窗口内的有效块形状。无效块返回 `[0, 0]`。 |

## 模板参数

```cpp
template <uint32_t CoreCount_ = 32, uint32_t GroupSize_ = 16, uint32_t CommBlockM_ = 64>
class HierarchicalCommSwizzle;
```

### [`HierarchicalCommSwizzle`](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L26)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `CoreCount_` | `uint32_t = 32` | 可分配的逻辑核数上限，须覆盖通信域内全部卡。 |
| `GroupSize_` | `uint32_t = 16` | 同一组连续的卡数。须与实际可走 UDMA 的分组一致。 |
| `CommBlockM_` | `uint32_t = 64` | 本卡 MTE 每块的最大行数，不改变网络路径的块数。 |

## 接口说明

### `HierarchicalCommSwizzle`

**源码** [`comm_block_hierarchical_swizzle.hpp` L46](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L46) · `Catccos::Comm::Block`

### 功能说明

根据本卡编号和 AIV 核号选择目标卡、通信方式及该核的块数。

### 函数原型

```cpp
HierarchicalCommSwizzle(DistMatrixCoord problemShape, uint32_t rank, uint32_t aicoreIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `problemShape` | `DistMatrixCoord` | `[每卡行数, 每卡列数, RankSize]`，三维，每维 `uint32_t`。前两维描述当前通信窗口的范围。 |
| `rank` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `aicoreIdx` | `uint32_t` | 当前 AIV 的物理编号，同时指定该核处理的对端卡号。 |

### 约束说明

`CoreCount_` 和 `CommBlockM_` 须为正数，`GroupSize_` 为 1 到 `CoreCount_`。通信组须与可用链路匹配。

### 调用示例

```cpp
// 每组 16 卡，本卡为 0，核 17 负责对端 17。
using Scheduler = Catccos::Comm::Block::HierarchicalCommSwizzle<32, 16, 64>;
Scheduler scheduler({257, 512, 32}, 0, 17);
```

### `IsValidProblem`

**源码** [`comm_block_hierarchical_swizzle.hpp` L67](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L67) · `Catccos::Comm::Block`

### 功能说明

检查总卡数在 1 到 CoreCount_ 之间且本卡编号有效。

### 函数原型

```cpp
bool IsValidProblem() const;
```

### 参数说明

无显式参数。

### 约束说明

只检查卡数及本卡编号。矩阵是否为空、当前核是否参与还需分别判断。

### 调用示例

```cpp
// 核对本轮通信域是否能由所选模板覆盖。
bool valid = scheduler.IsValidProblem();
```

### `IsActiveCore`

**源码** [`comm_block_hierarchical_swizzle.hpp` L73](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L73) · `Catccos::Comm::Block`

### 功能说明

判断当前核是否分到了有效的对端卡。

### 函数原型

```cpp
bool IsActiveCore() const;
```

### 参数说明

无显式参数。

### 约束说明

当前核号须小于总卡数才参与。即使为活动核，空矩阵的循环次数仍为 0。

### 调用示例

```cpp
// 只给参与通信的 AIV 核分配对端。
if (scheduler.IsActiveCore()) {
    auto peer = scheduler.GetPeer();
}
```

### `GetTransport`

**源码** [`comm_block_hierarchical_swizzle.hpp` L77](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L77) · `Catccos::Comm::Block`

### 功能说明

返回当前核使用的 MTE、UDMA 或 RDMA。

### 函数原型

```cpp
CopyTransport GetTransport() const;
```

### 参数说明

无显式参数。

### 约束说明

仅在 `IsActiveCore()` 为真时查询。链路按配置的组大小选择，调用前须确认硬件支持。

### 调用示例

```cpp
// AllToAll 中，同卡用 MTE，同组其他卡用 UDMA，跨组用 RDMA。
auto transport = scheduler.GetTransport();
```

### `GetPeer`

**源码** [`comm_block_hierarchical_swizzle.hpp` L80](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L80) · `Catccos::Comm::Block`

### 功能说明

返回当前核处理的对端卡号，数值等于传入的 AIV 核号。

### 函数原型

```cpp
uint32_t GetPeer() const;
```

### 参数说明

无显式参数。

### 约束说明

仅对活动核有效，空闲核的编号可能超出通信域。

### 调用示例

```cpp
// 用对端卡号选择当前核的发送分片。
auto peer = scheduler.GetPeer();
```

### `GetQpIndex`

**源码** [`comm_block_hierarchical_swizzle.hpp` L84](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L84) · `Catccos::Comm::Block`

### 功能说明

返回起始队列号 0。多个 QP 的数据切分由搬运层完成。

### 函数原型

```cpp
uint32_t GetQpIndex() const;
```

### 参数说明

无显式参数。

### 约束说明

只返回初始 QP 编号。多 QP 的数据分片由搬运块负责。

### 调用示例

```cpp
// 获取当前对端的首个队列编号 0。
auto firstQp = scheduler.GetQpIndex();
```

### `GetCommBlockM`

**源码** [`comm_block_hierarchical_swizzle.hpp` L87](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L87) · `Catccos::Comm::Block`

### 功能说明

返回本卡 MTE 每个通信块最多覆盖的行数。

### 函数原型

```cpp
uint32_t GetCommBlockM() const;
```

### 参数说明

无显式参数。

### 约束说明

该行数只用于 MTE 路径。UDMA 和 RDMA 覆盖当前完整通信窗口。

### 调用示例

```cpp
// 查询每次本卡拷贝的最大行数。
auto maxRows = scheduler.GetCommBlockM();
```

### `GetGroupSize`

**源码** [`comm_block_hierarchical_swizzle.hpp` L90](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L90) · `Catccos::Comm::Block`

### 功能说明

返回分组大小，用于区分组内和组间通信。

### 函数原型

```cpp
uint32_t GetGroupSize() const;
```

### 参数说明

无显式参数。

### 约束说明

结果为编译期分组大小。每组使用连续的卡号，组内须能使用 UDMA。

### 调用示例

```cpp
// 按卡号定位当前对端所属的组。
auto peerGroup = scheduler.GetPeer() / scheduler.GetGroupSize();
```

### `GetAicoreIdx`

**源码** [`comm_block_hierarchical_swizzle.hpp` L93](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L93) · `Catccos::Comm::Block`

### 功能说明

返回构造时传入的 AIV 核号。

### 函数原型

```cpp
uint32_t GetAicoreIdx() const;
```

### 参数说明

无显式参数。

### 约束说明

返回构造时传入的物理 AIV 核号，空闲核也能查询。

### 调用示例

```cpp
// 在本轮调度中记录负责操作的核号。
auto core = scheduler.GetAicoreIdx();
```

### `GetRealCore`

**源码** [`comm_block_hierarchical_swizzle.hpp` L96](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L96) · `Catccos::Comm::Block`

### 功能说明

返回模板指定的核数上限，空闲核也计入。

### 函数原型

```cpp
uint32_t GetRealCore() const;
```

### 参数说明

无显式参数。

### 约束说明

返回模板配置的核数上限。实际参与搬运的核须再用 `IsActiveCore()` 判断。

### 调用示例

```cpp
// 检查调度器可覆盖的最大卡数。
auto capacity = scheduler.GetRealCore();
```

### `GetCoreLoop`

**源码** [`comm_block_hierarchical_swizzle.hpp` L101](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L101) · `Catccos::Comm::Block`

### 功能说明

返回本核在当前通信窗口的块数。网络路径有工作时为 1，空闲为 0。

### 函数原型

```cpp
uint32_t GetCoreLoop() const;
```

### 参数说明

无显式参数。

### 约束说明

计数以当前通信窗口为单位。空窗口或空闲核为 0，非空网络路径为 1，MTE 路径按块高向上取整。

### 调用示例

```cpp
// 逐块处理本核负责的数据。
for (uint32_t i = 0; i < scheduler.GetCoreLoop(); ++i) {
    auto block = scheduler.GetBlockCoord(i);
}
```

### `GetBlockCoord`

**源码** [`comm_block_hierarchical_swizzle.hpp` L104](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L104) · `Catccos::Comm::Block`

### 功能说明

返回块编号对应的坐标，包含所在卡维度。

### 函数原型

```cpp
DistMatrixCoord GetBlockCoord(uint32_t commIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前窗口内本核的块序号，取值小于 GetCoreLoop()。 |

返回 `[commIdx, 0, peer]`，三维，每维 `uint32_t`。每块覆盖全部列，列块号固定为 0。

### 约束说明

`commIdx` 从 0 开始，小于 `GetCoreLoop()`。该函数只生成坐标，不做越界检查。

### 调用示例

```cpp
// 获得 [行块号, 0, 对端卡号]。
auto block = scheduler.GetBlockCoord(commIdx);
```

### `IsValidBlock`

**源码** [`comm_block_hierarchical_swizzle.hpp` L107](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L107) · `Catccos::Comm::Block`

### 功能说明

检查块属于当前对端、列号为 0 且行块号未越界。

### 函数原型

```cpp
bool IsValidBlock(DistMatrixCoord block) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `block` | `DistMatrixCoord` | `[row, column, rank]`，三维，每维 `uint32_t`。当前任务的块坐标，以块为单位。 |

### 约束说明

卡号须与本核负责的对端匹配，列块号为 0，行块号在本轮范围内。

### 调用示例

```cpp
// 使用块坐标前先检查所属卡和行块编号。
bool valid = scheduler.IsValidBlock(block);
```

### `GetBlockOffsetInRank`

**源码** [`comm_block_hierarchical_swizzle.hpp` L114](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L114) · `Catccos::Comm::Block`

### 功能说明

返回当前窗口内的元素偏移，列偏移为 0。无效块返回 `[UINT32_MAX, UINT32_MAX]`。

### 函数原型

```cpp
MatrixCoord GetBlockOffsetInRank(MatrixCoord block) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `block` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。当前任务的块坐标，以块为单位。 |

返回 `[行偏移, 0]`，二维，每维 `uint32_t`。有效的 MTE 块从第 `block.row() × COMM_BLOCK_M` 行开始，网络块从第 0 行开始。

### 约束说明

传入二维卡内块号。返回值相对当前窗口，访问完整张量时还需加上窗口起点。

### 调用示例

```cpp
// 去掉卡号维，再求本卡矩阵内的元素偏移。
auto offset = scheduler.GetBlockOffsetInRank({block.row(), block.column()});
```

### `GetActualBlockShape`

**源码** [`comm_block_hierarchical_swizzle.hpp` L123](../../../../../include/catccos/comm/block/comm_block_hierarchical_swizzle.hpp#L123) · `Catccos::Comm::Block`

### 功能说明

返回窗口内的有效块形状。无效块返回 `[0, 0]`。

### 函数原型

```cpp
MatrixCoord GetActualBlockShape(MatrixCoord block) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `block` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。当前任务的块坐标，以块为单位。 |

返回 `[有效行数, 有效列数]`，二维，每维 `uint32_t`。MTE 的尾块取剩余行数，UDMA 和 RDMA 取整个窗口的形状。

### 约束说明

输入为块号。MTE 的最后一块按剩余行数裁剪，网络路径取当前窗口的全部行列。

### 调用示例

```cpp
// 行数 257、块高 64 时，本卡第 5 块只搬 1 行。
auto shape = scheduler.GetActualBlockShape({block.row(), block.column()});
```

## 综合示例

卡 0 参与 32 卡 AllToAll，每组 16 卡。每个对端在当前窗口都有 257 行、512 列，`CommBlockM_ = 64`。

| AIV 核 | 对端 | 通信方式 | 块数 | 窗口内的行范围 |
| --- | --- | --- | --- | --- |
| 0 | 卡 0 | MTE | 5 | `[0, 64)`、`[64, 128)`、`[128, 192)`、`[192, 256)`、`[256, 257)` |
| 1 | 卡 1 | UDMA | 1 | `[0, 257)` |
| 17 | 卡 17 | RDMA | 1 | `[0, 257)` |

表中块数由调度器给出。网络块还可由[分层块搬运](comm_block_hierarchical_copy.md)分给多个 QP。

```cpp
// 32 卡 AllToAll，每 16 卡一组。AIV 核 17 从卡 0 发往卡 17。
using Scheduler = Catccos::Comm::Block::HierarchicalCommSwizzle<32, 16, 64>;
Scheduler scheduler({257, 512, 32}, 0, 17);
auto peer = scheduler.GetPeer();             // 17
auto transport = scheduler.GetTransport();   // Rdma
auto loops = scheduler.GetCoreLoop();        // 1，覆盖全部 257 行
```

## 样例与源码

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h)
- [`ascend950_hierarchical_alltoall`](../../../../../examples/ascend950_hierarchical_alltoall/README.md) · [`ascend950_hierarchical_alltoall_device.h`](../../../../../examples/ascend950_hierarchical_alltoall/ascend950_hierarchical_alltoall_device.h)
- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README.md) · [`ascend950_quant_matmul_alltoall_device.h`](../../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h)
