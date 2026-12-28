# BlockCommSchedulerAllToAllVGmm

[English](../../../../en/api/comm/block/comm_block_scheduler_alltoallv_gmm.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

按各专家的 Token 数分配输入搬运任务。

适用算子　AllToAllV GMM、Dispatch GMM　·　模型类型　MoE

**继承关系** `BlockCommSchedulerAllToAllVGmm` 是非模板结构体。所属命名空间为 `Catlass::Gemm::Block`。无显式基类。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`BlockCommSchedulerAllToAllVGmm`](#blockcommscheduleralltoallvgmm) | 按来源卡分配专家输入，计算各专家的接收行起点。 |
| [`GetCommLoops`](#getcommloops) | 返回当前核分配到的 EP 任务数。 |
| [`SetCommCore`](#setcommcore) | 设置本轮负责搬运的核号及核数。 |
| [`GetBlockOffset`](#getblockoffset) | 返回 `[coreIdx + commIdx × coreNum, 0]`，第一维标识本轮处理的 EP 编号。 |
| [`GetCumsumForMMAIV`](#getcumsumformmaiv) | 对每个本地专家沿来源卡方向累加 Token 数，写出包含当前来源卡的前缀和。 |
| [`UpdateLocalExpertIdx`](#updatelocalexpertidx) | 记录当前处理的本地专家编号。 |
| [`GetLocalExpertIdx`](#getlocalexpertidx) | 返回当前本地专家编号。 |
| [`UpdatePrevGroupSum`](#updateprevgroupsum) | 更新上一组专家的累计行数。 |
| [`UpdateSrcPrevSum`](#updatesrcprevsum) | 更新各来源的累计行数。 |
| [`GetPrevGroupSum`](#getprevgroupsum) | 返回此前各组已经处理的行数。 |
| [`GetSrcPrevSum`](#getsrcprevsum) | 返回此前各来源已经处理的行数。 |
| [`GetRemapperDst`](#getremapperdst) | 生成目标矩阵的坐标映射。 |
| [`RemapActualBlockShape`](#remapactualblockshape) | 按当前 EP 编号和本地专家号查表，返回有效形状 `[Token 数, K]`。 |

## 接口说明

### `BlockCommSchedulerAllToAllVGmm`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L56](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L56) · `Catlass::Gemm::Block`

### 功能说明

按来源卡分配专家输入，计算各专家的接收行起点。

### 函数原型

```cpp
BlockCommSchedulerAllToAllVGmm(
    uint32_t rank_, uint32_t rankSize_, int32_t expertPerRank_, int32_t EP_, GemmCoord problemShape_,
    uint32_t coreIdx_, uint32_t coreNum_, AscendC::GlobalTensor<int32_t>& tokenPerExpert_,
    AscendC::GlobalTensor<int32_t>& cumsumMM_, Arch::Resource<ArchTag> const& resource);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rank_` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `rankSize_` | `uint32_t` | 总卡数，即 RankSize。 |
| `expertPerRank_` | `int32_t` | 每卡负责的本地专家数。 |
| `EP_` | `int32_t` | 专家并行卡数。 |
| `problemShape_` | `GemmCoord` | 矩阵乘形状 `[M, N, K]`，三维，每维 `uint32_t`。本调度器采用 K 作为有效列数。 |
| `coreIdx_` | `uint32_t` | 参与本次分工的逻辑核号，从 0 开始。 |
| `coreNum_` | `uint32_t` | 参与分工的逻辑核数，用作循环步长。 |
| `tokenPerExpert_` | `AscendC::GlobalTensor<int32_t>&` | 按来源卡、目标 EP 和本地专家编号排列的 Token 数表。 |
| `cumsumMM_` | `AscendC::GlobalTensor<int32_t>&` | 本卡各专家的 Token 数前缀和，形状为 `[EP, expertPerRank]`。 |
| `resource` | `Arch::Resource<ArchTag> const&` | 当前核可用的 UB、L1 和流水资源。 |

### 约束说明

`expertPerRank` 和 `EP` 须为正，`coreIdx < coreNum`。末核计算前缀和。构造函数内部调用 `AscendC::SyncAll<true>()`，各参与核须一同进入。

### 调用示例

```cpp
// 为本核建立专家分组和跨卡行偏移。
Catlass::Gemm::Block::BlockCommSchedulerAllToAllVGmm scheduler(
    rank, rankSize, expertPerRank, ep, problemShape, coreIdx, coreNum, tokenPerExpert, cumsumMM, resource);
```

### `GetCommLoops`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L87](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L87) · `Catlass::Gemm::Block`

### 功能说明

返回当前核分配到的 EP 任务数。

### 函数原型

```cpp
uint32_t GetCommLoops();
```

### 参数说明

无显式参数。

### 约束说明

轮数取决于本核编号和参与核数，空闲核的轮数可以为 0。

### 调用示例

```cpp
// 各核只遍历自己负责的 EP 分片。
auto rounds = scheduler.GetCommLoops();
```

### `SetCommCore`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L102](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L102) · `Catlass::Gemm::Block`

### 功能说明

设置本轮负责搬运的核号及核数。

### 函数原型

```cpp
void SetCommCore(uint32_t coreIdx_, uint32_t coreNum_);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `coreIdx_` | `uint32_t` | 参与本次分工的逻辑核号，从 0 开始。 |
| `coreNum_` | `uint32_t` | 参与分工的逻辑核数，用作循环步长。 |

### 约束说明

`coreIdx_` 必须小于新核数。在查询任务前调用，切换核号会重算本核的起始位置。

### 调用示例

```cpp
// 切到专门参与搬运的核组。
scheduler.SetCommCore(commCoreIdx, commCoreNum);
```

### `GetBlockOffset`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L116](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L116) · `Catlass::Gemm::Block`

### 功能说明

返回 `[coreIdx + commIdx × coreNum, 0]`，第一维标识本轮处理的 EP 编号。

### 函数原型

```cpp
MatrixCoord GetBlockOffset(uint32_t commIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `commIdx` | `uint32_t` | 当前通信轮次，从 0 开始。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

`commIdx` 须小于本核的 `GetCommLoops()`。结果第 1 维是 EP 编号，仍须通过映射取得矩阵的元素位置。

### 调用示例

```cpp
// 确定本轮访问的 EP 分片。
auto offset = scheduler.GetBlockOffset(commIdx);
```

### `GetCumsumForMMAIV`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L123](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L123) · `Catlass::Gemm::Block`

### 功能说明

对每个本地专家沿来源卡方向累加 Token 数，写出包含当前来源卡的前缀和。

### 函数原型

```cpp
void GetCumsumForMMAIV(
    AscendC::GlobalTensor<int32_t>& tokenPerExpert, AscendC::GlobalTensor<int32_t>& result,
    Arch::Resource<ArchTag> const& resource);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tokenPerExpert` | `AscendC::GlobalTensor<int32_t>&` | 按来源卡、目标 EP 和本地专家编号排列的 Token 数表。 |
| `result` | `AscendC::GlobalTensor<int32_t>&` | 前缀和写入位置，形状为 `[EP, expertPerRank]`。 |
| `resource` | `Arch::Resource<ArchTag> const&` | 当前核可用的 UB、L1 和流水资源。 |

### 约束说明

构造时末核已执行此操作，通常无需重复调用。计算使用 UB 起始区域，写入期间不能并发改写该区域。

### 调用示例

```cpp
// 需要重建专家前缀和时，仅由指定核执行。
if (coreIdx == coreNum - 1) {
    scheduler.GetCumsumForMMAIV(tokenPerExpert, cumsumMM, resource);
}
```

### `UpdateLocalExpertIdx`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L155](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L155) · `Catlass::Gemm::Block`

### 功能说明

记录当前处理的本地专家编号。

### 函数原型

```cpp
void UpdateLocalExpertIdx(int32_t localExpertIdx);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `localExpertIdx` | `int32_t` | 本地专家或指定专家的索引。 |

### 约束说明

使用本地专家编号，取值范围为 `[0, expertPerRank)`。切换专家时须同步更新其起始行。

### 调用示例

```cpp
// 开始处理下一名本地专家。
scheduler.UpdateLocalExpertIdx(localExpertIdx);
```

### `GetLocalExpertIdx`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L158](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L158) · `Catlass::Gemm::Block`

### 功能说明

返回当前本地专家编号。

### 函数原型

```cpp
int32_t GetLocalExpertIdx();
```

### 参数说明

无显式参数。

### 约束说明

读取上次设置的本地编号，初值为 0。不能直接当作全局专家号。

### 调用示例

```cpp
// 查询当前专家在本卡的序号。
auto expert = scheduler.GetLocalExpertIdx();
```

### `UpdatePrevGroupSum`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L161](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L161) · `Catlass::Gemm::Block`

### 功能说明

更新上一组专家的累计行数。

### 函数原型

```cpp
void UpdatePrevGroupSum();
```

### 参数说明

无显式参数。

### 约束说明

当前专家的前缀和须就绪。每处理完一个专家只更新一次，重复调用会重复累加。

### 调用示例

```cpp
// 当前专家处理完成，推进下一组的行起点。
scheduler.UpdatePrevGroupSum();
```

### `UpdateSrcPrevSum`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L167](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L167) · `Catlass::Gemm::Block`

### 功能说明

更新各来源的累计行数。

### 函数原型

```cpp
void UpdateSrcPrevSum(uint32_t rows);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `rows` | `uint32_t` | 本次处理的有效行数。 |

### 约束说明

`rows` 传本次新增的有效行数，不能重复计入之前的行。

### 调用示例

```cpp
// 跳过已经发送或读取的 Token。
scheduler.UpdateSrcPrevSum(actualShape.row());
```

### `GetPrevGroupSum`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L170](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L170) · `Catlass::Gemm::Block`

### 功能说明

返回此前各组已经处理的行数。

### 函数原型

```cpp
int32_t GetPrevGroupSum();
```

### 参数说明

无显式参数。

### 约束说明

该值按行计。切换专家前须先按当前专家完成情况更新累计值。

### 调用示例

```cpp
// 取得前面各专家合计占用的行数。
auto groupBegin = scheduler.GetPrevGroupSum();
```

### `GetSrcPrevSum`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L173](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L173) · `Catlass::Gemm::Block`

### 功能说明

返回此前各来源已经处理的行数。

### 函数原型

```cpp
int32_t GetSrcPrevSum();
```

### 参数说明

无显式参数。

### 约束说明

按行返回，初值已计入本卡之前的分片。调用方负责逐批累加实际行数。

### 调用示例

```cpp
// 查询本次应从输入的哪一行开始。
auto row = scheduler.GetSrcPrevSum();
```

### `GetRemapperDst`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L203](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L203) · `Catlass::Gemm::Block`

### 功能说明

生成目标矩阵的坐标映射。

### 函数原型

```cpp
const RemapperDst GetRemapperDst();
```

### 参数说明

无显式参数。

### 约束说明

映射保存调度器指针。应用映射前，确保当前专家编号和前缀和均已更新。

### 调用示例

```cpp
// 定位矩阵乘输入中的专家分片。
auto remapperDst = scheduler.GetRemapperDst();
auto rowOffset = remapperDst(offset);
```

### `RemapActualBlockShape`

**源码** [`comm_block_scheduler_alltoallv_gmm.hpp` L206](../../../../../include/catccos/comm/block/comm_block_scheduler_alltoallv_gmm.hpp#L206) · `Catlass::Gemm::Block`

### 功能说明

按当前 EP 编号和本地专家号查表，返回有效形状 `[Token 数, K]`。

### 函数原型

```cpp
MatrixCoord RemapActualBlockShape(MatrixCoord const& blockOffset, RemapperDst const& remapperDst) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `blockOffset` | `MatrixCoord const&` | `[EP 编号, 0]`，二维，每维 `uint32_t`。来自 `GetBlockOffset`。 |
| `remapperDst` | `RemapperDst const&` | 对应矩阵的坐标映射，描述分片的起点和范围。 |

返回值为 `[row, column]`，二维，每维 `uint32_t`。

### 约束说明

`blockOffset.row()` 表示 EP 编号。有效行数由该专家的 Token 数决定，列数取 `K`。

### 调用示例

```cpp
// 按专家实际的 Token 数裁剪矩阵乘输入。
auto actualShape = scheduler.RemapActualBlockShape(offset, remapperDst);
```

## 样例与源码

- [`alltoallv_gmm_v2`](../../../../../examples/alltoallv_gmm_v2/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/alltoallv_gmm_v2/alltoallv_gmm_v2_device.h)
- [`ascend950_dispatch_ffn_combine`](../../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
- [`dispatch_ffn_combine`](../../../../../examples/dispatch_ffn_combine/README.md) · [`dispatch_ffn_combine_device.h`](../../../../../examples/dispatch_ffn_combine/dispatch_ffn_combine_device.h)
- [`dispatch_gmm`](../../../../../examples/dispatch_gmm/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm/alltoallv_gmm_v2_device.h)
- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)
- [`dispatch_gmm_swiglu`](../../../../../examples/dispatch_gmm_swiglu/README.md) · [`alltoallv_gmm_v2_device.h`](../../../../../examples/dispatch_gmm_swiglu/alltoallv_gmm_v2_device.h)
