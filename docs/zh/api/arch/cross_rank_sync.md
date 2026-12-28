# CrossRankSync

[English](../../../en/api/arch/cross_rank_sync.md)

> [代码位置](../../../../include/catccos/arch/cross_rank_sync.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../README.md)

## 概述

通过同步标记协调本卡和对端的执行进度。

适用算子　AllGather MatMul（RDMA 写）　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`SetRankFlag`](#setrankflag) | 把一个 64 位标记写入本卡 GM 的指定槽。 |
| [`SetRemoteRankFlag`](#setremoterankflag) | 将本卡已准备好的标记槽异步写到指定对端。 |
| [`FinalizeRemoteRankFlag`](#finalizeremoterankflag) | 等待发往指定对端的 RoCE 写请求完成。 |
| [`CheckRankFlag`](#checkrankflag) | 等待本卡的标记恰好等于指定值。 |
| [`CheckRemoteRankFlag`](#checkremoterankflag) | 等待对端的标记恰好等于指定值。 |
| [`CheckRankOverFlag`](#checkrankoverflag) | 等待本卡的标记大于或等于指定值。 |
| [`CrossRankSync`](#crossranksync) | 向其他卡发布本卡标记，并分核等待各来源卡的标记。 |
| [`ResetFlags`](#resetflags) | 从 0 号槽开始，依次将指定数量的同步标记清零。 |

## `SetRankFlag`

**源码** [`cross_rank_sync.hpp` L35](../../../../include/catccos/arch/cross_rank_sync.hpp#L35) · 设备函数 · `Catccos::Arch`

### 功能说明

把一个 64 位标记写入本卡 GM 的指定槽。

### 函数原型

```cpp
void SetRankFlag(__ubuf__ int32_t* ctrlFlagsUB, __gm__ int32_t* buff, int64_t flag);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | 临时 | 本卡 UB 临时区，至少容纳 32 字节。接口按 int64_t 访问，使用首个 64 位值作为标记。 |
| `buff` | `__gm__ int32_t*` | 输出 | 本卡可写的 32 字节标记槽起始地址。 |
| `flag` | `int64_t` | 输入 | 写入槽内首个 int64_t 的标记值。 |

### 输出 void。通过 MTE3 将 32 字节写回 buff，首个 int64_t 为 flag。函数等待本次 MTE3 写回完成

### 约束说明

一次拷贝覆盖四个 int64_t，只有第一个值用于比较。不要在同一槽的后 24 字节存放其他有效数据。

### 调用示例

```cpp
// 准备本轮跨卡通知，先在本卡的独立槽中写入进度。
Catccos::Arch::SetRankFlag(ctrlFlagsUB, buff, flag);
```

**相关接口** [`SetRemoteRankFlag`](#setremoterankflag)、[`CheckRankFlag`](#checkrankflag)

## `SetRemoteRankFlag`

**源码** [`cross_rank_sync.hpp` L60](../../../../include/catccos/arch/cross_rank_sync.hpp#L60) · 设备函数 · `Catccos::Arch`

### 功能说明

将本卡已准备好的标记槽异步写到指定对端。

### 函数原型

```cpp
void SetRemoteRankFlag(__gm__ int32_t* buff, int64_t flag, uint32_t peerIdx);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `buff` | `__gm__ int32_t*` | 输入 | 本卡对称区中的源槽。SHMEM 用同一地址和 peerIdx 定位对端目标槽。 |
| `flag` | `int64_t` | 保留 | 当前函数体未读取该参数。实际发送值取自 buff 的前 8 字节。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号，从 0 开始。底层 RoCE 操作使用该对端的 QP 0。 |

### 输出 void。提交一次 32 字节的 RoCE PUT，请求返回时传输可能仍在进行。对端的目标是同偏移的对称槽

### 约束说明

先用 SetRankFlag 写入 buff，再调用本接口。向多个对端提交后，逐个调用 FinalizeRemoteRankFlag，全部完成后再改写源槽。

### 调用示例

**AllGather MatMul（RDMA 写）** · AIV 在本轮数据传输后通知对端

在 CrossRankSync 内，本卡负责发送的 AIV 把本轮进度写到对端。这里展示一个对端的操作，接收侧等到标记后再通知 AIC。

```cpp
// syncAddr 指向本卡在本轮使用的对称标记槽。先写入本轮进度。
auto* buff = reinterpret_cast<__gm__ int32_t*>(syncAddr);
Catccos::Arch::SetRankFlag(ctrlFlagsUB, buff, flagData);

// 把槽中的内容写到对端同一偏移。传入 flagData 不会代替上一步写槽。
Catccos::Arch::SetRemoteRankFlag(buff, flagData, peerIdx);

// 等待发给该对端的写请求完成，不表示对端已消费数据。
Catccos::Arch::FinalizeRemoteRankFlag(peerIdx);
```

**源码位置** [算子同步点 L344](../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L344) · [标记发送 L178](../../../../include/catccos/arch/cross_rank_sync.hpp#L178)

**相关接口** [`SetRankFlag`](#setrankflag)、[`FinalizeRemoteRankFlag`](#finalizeremoterankflag)

## `FinalizeRemoteRankFlag`

**源码** [`cross_rank_sync.hpp` L76](../../../../include/catccos/arch/cross_rank_sync.hpp#L76) · 设备函数 · `Catccos::Arch`

### 功能说明

等待发往指定对端的 RoCE 写请求完成。

### 函数原型

```cpp
void FinalizeRemoteRankFlag(uint32_t peerIdx);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号，从 0 开始。底层 RoCE 操作使用该对端的 QP 0。 |

### 输出 void。调用 aclshmemx_roce_quiet 等待该对端 QP 0 的在途操作完成

### 约束说明

同一源槽如果发给多张卡，要对每张卡分别等待。本接口不等待接收方读取标记。

### 调用示例

```cpp
// 复用发送槽前，等发向这张卡的标记传输完成。
Catccos::Arch::FinalizeRemoteRankFlag(peerIdx);
```

**相关接口** [`SetRemoteRankFlag`](#setremoterankflag)、[`CrossRankSync`](#crossranksync-1)

## `CheckRankFlag`

**源码** [`cross_rank_sync.hpp` L83](../../../../include/catccos/arch/cross_rank_sync.hpp#L83) · 设备函数 · `Catccos::Arch`

### 功能说明

等待本卡的标记恰好等于指定值。

### 函数原型

```cpp
void CheckRankFlag(
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff,
    int64_t flag);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | 临时 | 本卡 UB 临时区，至少容纳 32 字节。接口按 int64_t 访问，使用首个 64 位值作为标记。 |
| `buff` | `__gm__ int32_t*` | 输入 | 本卡可读的 32 字节 GM 槽。每次读入 UB 后只比较第一个 int64_t。 |
| `flag` | `int64_t` | 输入 | 需要精确匹配的 64 位标记值。 |

### 输出 void。读到 v == flag 后返回。轮询没有超时或失败返回值

### 约束说明

例如目标值为 3，当前值为 4 时仍会等待。若写方已越过 3 且不会再写入 3，调用将持续阻塞。

### 调用示例

```cpp
// 接收侧等本卡标记槽恰好等于目标轮次。
Catccos::Arch::CheckRankFlag(ctrlFlagsUB, buff, flag);
```

**相关接口** [`CheckRankOverFlag`](#checkrankoverflag)、[`CheckRemoteRankFlag`](#checkremoterankflag)

## `CheckRemoteRankFlag`

**源码** [`cross_rank_sync.hpp` L106](../../../../include/catccos/arch/cross_rank_sync.hpp#L106) · 设备函数 · `Catccos::Arch`

### 功能说明

等待对端的标记恰好等于指定值。

### 函数原型

```cpp
void CheckRemoteRankFlag(
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff,
    int64_t flag,
    uint32_t peerIdx);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | 临时 | 本卡 UB 临时区，至少容纳 32 字节。接口按 int64_t 访问，使用首个 64 位值作为标记。 |
| `buff` | `__gm__ int32_t*` | 读写 | 本卡对称区中的临时槽。每次 GET 都用对端同偏移的 32 字节覆盖该槽。 |
| `flag` | `int64_t` | 输入 | 需要精确匹配的 64 位标记值。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号，从 0 开始。底层 RoCE 操作使用该对端的 QP 0。 |

### 输出 void。读到 v == flag 后返回。轮询没有超时或失败返回值

### 约束说明

每轮对目标卡执行 RoCE GET，等待 QP 0 完成，再把本卡 GM 槽读入 UB 比较。调用期间不要把 buff 作为其他操作的源槽。

### 调用示例

```cpp
// 用本卡对应槽作暂存，查询对端发布的进度。
Catccos::Arch::CheckRemoteRankFlag(ctrlFlagsUB, buff, flag, peerIdx);
```

**相关接口** [`CheckRankFlag`](#checkrankflag)

## `CheckRankOverFlag`

**源码** [`cross_rank_sync.hpp` L139](../../../../include/catccos/arch/cross_rank_sync.hpp#L139) · 设备函数 · `Catccos::Arch`

### 功能说明

等待本卡的标记大于或等于指定值。

### 函数原型

```cpp
void CheckRankOverFlag(
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff,
    int64_t flag);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | 临时 | 本卡 UB 临时区，至少容纳 32 字节。接口按 int64_t 访问，使用首个 64 位值作为标记。 |
| `buff` | `__gm__ int32_t*` | 输入 | 本卡可读的 32 字节 GM 槽。每次读入 UB 后只比较第一个 int64_t。 |
| `flag` | `int64_t` | 输入 | 允许继续执行的最小进度值。 |

### 输出 void。读到 v >= flag 后返回。轮询没有超时或失败返回值

### 约束说明

例如目标值为 3，当前值为 4 时立即满足条件，适用于单调递增的进度。

### 调用示例

```cpp
// 消费一轮数据前，等本卡的进度至少达到目标值。
Catccos::Arch::CheckRankOverFlag(ctrlFlagsUB, buff, flag);
```

**相关接口** [`CheckRankFlag`](#checkrankflag)、[`CheckRemoteRankFlag`](#checkremoterankflag)

## `CrossRankSync`

**源码** [`cross_rank_sync.hpp` L163](../../../../include/catccos/arch/cross_rank_sync.hpp#L163) · 设备函数 · `Catccos::Arch`

### 功能说明

向其他卡发布本卡标记，并分核等待各来源卡的标记。

**执行过程** 仅子核号为 0 的 AIV 执行收发。coreIdx 等于 rank 的核先写本卡槽，再向其他卡提交 PUT，并逐卡等待完成。其余 coreIdx 小于 rankSize 的参与核各自等待一个来源。

### 函数原型

```cpp
void CrossRankSync(
    int32_t flagIdx,
    int64_t flagData,
    int32_t rank,
    int32_t rankSize,
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `flagIdx` | `int32_t` | 输入 | 可选 FLAG_ZERO_IDX、FLAG_ONE_IDX 或 FLAG_TWO_IDX，分别为 0、1、2。各卡在同一次同步使用相同槽号。 |
| `flagData` | `int64_t` | 输入 | 本次同步写入和等待的 64 位标记，各卡取值一致，须与旧标记区分。 |
| `rank` | `int32_t` | 输入 | 本卡编号，范围为 0 至 rankSize − 1。 |
| `rankSize` | `int32_t` | 输入 | 参与同步的总卡数。各卡使用相同的卡数和卡号映射。 |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | 临时 | 本卡 UB 临时区，至少容纳 32 字节。接口按 int64_t 访问，使用首个 64 位值作为标记。 |
| `buff` | `__gm__ int32_t*` | 读写 | 本卡对称区基址。标记区从基址后 1000 MiB 开始，需额外预留 rankSize × 3 × 32 字节。 |

### 输出 void。发送核完成对各对端的写入，负责接收的核分别等到对应来源的槽值等于 flagData

### 约束说明

按字节计算，来源卡 r 的槽偏移为 1000 MiB + (3 × r + flagIdx) × 32。启动的核组需覆盖所有来源卡。函数前后的 PIPE_ALL 只约束当前核的流水，调用方还需按消费范围安排卡内会合。

### 调用示例

**AllGather MatMul（RDMA 写）** · AIV 完成本轮聚集后通知 AIC

同步点位于本轮 RDMA 写之后、计算核读取接收槽之前。两次卡内会合分别保证发送前本卡到齐，以及放行 AIC 前各来源的标记都已等到。

```cpp
// 本卡参与搬运的 AIV 先会合，避免提前发布本轮完成标记。
Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
Catccos::Arch::CrossRankSync(
    Catccos::Arch::FLAG_ZERO_IDX, commIdx + 1, params.rankIdx, params.rankSize,
    ctrlFlagsUB, reinterpret_cast<__gm__ int32_t*>(params.ptrSymmetric));

// 各核分别等到对应来源的标记后，再通知本卡 AIC 使用当前槽。
Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishCompute[stageId]);
```

**源码位置** [本轮同步 L344](../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L344)

**相关接口** [`SetRankFlag`](#setrankflag)、[`SetRemoteRankFlag`](#setremoterankflag)、[`FinalizeRemoteRankFlag`](#finalizeremoterankflag)、[`CheckRankFlag`](#checkrankflag)

## `ResetFlags`

**源码** [`cross_rank_sync.hpp` L195](../../../../include/catccos/arch/cross_rank_sync.hpp#L195) · 设备函数 · `Catccos::Arch`

### 功能说明

从 0 号槽开始，依次将指定数量的同步标记清零。

### 函数原型

```cpp
void ResetFlags(
    int32_t numFlags,
    int32_t rank,
    int32_t rankSize,
    __ubuf__ int32_t* ctrlFlagsUB,
    __gm__ int32_t* buff);
```

### 参数说明

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `numFlags` | `int32_t` | 输入 | 要处理的槽数，有效范围为 0 至 3。传 0 时不执行循环。 |
| `rank` | `int32_t` | 输入 | 本卡编号，范围为 0 至 rankSize − 1。 |
| `rankSize` | `int32_t` | 输入 | 参与同步的总卡数。各卡使用相同的卡数和卡号映射。 |
| `ctrlFlagsUB` | `__ubuf__ int32_t*` | 临时 | 本卡 UB 临时区，至少容纳 32 字节。接口按 int64_t 访问，使用首个 64 位值作为标记。 |
| `buff` | `__gm__ int32_t*` | 读写 | 本卡对称区基址。标记区从基址后 1000 MiB 开始，需额外预留 rankSize × 3 × 32 字节。 |

引用此文件　[MX 量化后聚集](../comm/kernel/mx_quant_allgather.md) · [量化后聚集](../comm/kernel/quant_allgather.md) · [量化后全交换](../comm/kernel/quant_alltoall.md) · [AllGather MatMul（RDMA 写）](../dgemm/kernel/allgather_matmul_with_rdma_write.md)

### 输出 void。按槽号从 0 开始调用 CrossRankSync，并把标记值设为 0

### 约束说明

确保上一轮使用这些槽的操作已结束。原值已经是 0 的槽会直接满足等待条件。

### 调用示例

```cpp
// 各卡在上一阶段结束后按相同顺序复位使用过的标记槽。
Catccos::Arch::ResetFlags(numFlags, rank, rankSize, ctrlFlagsUB, buff);
```

**相关接口** [`CrossRankSync`](#crossranksync)
