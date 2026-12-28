# AllToAll MatMul （BF16 / MXFP8）

[English](../../../../en/api/dgemm/kernel/ascend950_alltoall_matmul_fused.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的分窗 AllToAll MatMul。沿行交换 A 的分片，接收端用各来源的 K 分片与本卡 B 的对应部分相乘并累加。支持 BF16 和 MXFP8 两条路径。样例的 `M` 表示本卡输出行数，`K` 表示完整归约长度。Host 将二者转换为输入 A 的总行数 `m = M × RankSize` 和本卡分片宽度 `localK = K / RankSize`，传入 `problemShape`。

## 类模板概述

[`Ascend950AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L353) 是类模板，无显式基类。[`Ascend950MxFp8AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L803) 和 [`Ascend950Bf16AllToAllMatmul`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L806) 是它的类型别名，分别将 `IsQuantized` 固定为 `true` 和 `false`。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L492) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockComm_, class BlockCommScheduler_, bool IsQuantized>
class Ascend950AllToAllMatmul {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params& params);
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 向其他卡的接收槽发送 A 的行块，MXFP8 路径同步发送缩放因子。本卡分片由矩阵核直接读取。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `IsQuantized` | `bool` | 设为 true 时使用 MXFP8 输入和两组 Scale，设为 false 时使用 BF16 输入。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### 环形窗口容量辅助接口

`AllToAllMatmul::GetRingBufferBytes`、`GetReadyBytes` 和 `GetSymmetricBytes` 按窗口行数、槽数、RankSize 及元素字节数计算发送、就绪标记和总对称区容量。Host 用这些结果分配对称区，Kernel 只接收已经分配好的基址。

### Kernel 参数

`Arguments` 是类型别名。`IsQuantized` 为 `false` 时选择 BF16 的 Host 参数，为 `true` 时选择 MXFP8 的 Host 参数。两条路径都由 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L463) 构造 `Params`。

#### Host · [`Bf16AllToAllMatmulArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L305)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `Catlass::GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。传入 `[m, N, localK]`，m 须能被 RankSize 整除，N 为 16 的倍数。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与交换的总卡数，至少为 2。 |
| `windowRows` | `uint32_t` | 每个窗口处理的行数，必须为 256 的正整数倍。 |
| `ptrA` | `GM_ADDR` | 本卡输入 A，行主序 `[m, localK]`，按目标卡号分成等长行块。 |
| `ptrB` | `GM_ADDR` | 本卡完整权重 B，列主序 `[localK × RankSize, N]`。 |
| `ptrC` | `GM_ADDR` | 本卡输出 C，行主序 `[m / RankSize, N]`，即样例中的 `[M, N]`。 |
| `ptrSymmetric` | `GM_ADDR` | 存放收发窗口、缩放因子和同步标记的对称内存，起始地址需按 512 字节对齐。 |
| `baseTicket` | `uint32_t = 0` | 起始同步编号。第 w 个窗口（从 0 开始）使用 `baseTicket + w + 1`，最后一个编号不得超出 uint32_t 范围。 |
| `requestedSlots` | `uint32_t = AllToAllMatmul::DEFAULT_RING_SLOTS` | 申请的环形缓冲槽数，至少为 2，默认常量对应 4 个槽。 |

#### Host · [`MxFp8AllToAllMatmulArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L318)

与上表同名、同类型的字段沿用相同含义，包括 `rankIdx`、`rankSize`、`windowRows`、`ptrA`、`ptrB`、`ptrC`、`ptrSymmetric`、`baseTicket`、`requestedSlots`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `Catlass::GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。传入 `[m, N, localK]`，m 须能被 RankSize 整除，N 为 16 的倍数。MXFP8 的 localK 须为 64 的倍数。 |
| `ptrScaleA` | `GM_ADDR` | A 的 MX 缩放因子，每行沿 localK 轴每 32 个值一组。 |
| `ptrScaleB` | `GM_ADDR` | B 的 MX 缩放因子，每列沿完整 K 轴每 32 个值一组。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp#L408)

与上表同名、同类型的字段沿用相同含义，包括 `rankIdx`、`rankSize`、`windowRows`、`baseTicket`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `chunkM` | `uint32_t` | 每个目标分到的行数，等于 `m / RankSize`，即样例中的 M。 |
| `recvSlotRows` | `uint32_t` | 接收槽为每个窗口预留的行数，包含对齐填充。 |
| `fullK` | `uint32_t` | 交换后参与矩阵乘的完整 K，等于 localK × RankSize。 |
| `localK` | `uint32_t` | 每张来源卡提供的 K 维长度。 |
| `n` | `uint32_t` | 输出 C 的列数，等于问题形状的 N。 |
| `slotCount` | `uint32_t` | 实际用于轮换接收数据的槽数。 |
| `windowCount` | `uint32_t` | 每个目标分片划分的窗口数，等于 chunkM / windowRows 向上取整。 |
| `ptrSourceA` | `__gm__ ElementComm*` | 原始 A，供 AIC 读取本卡行块、AIV 定位各目标的待发送行块。 |
| `ptrTxA` | `__gm__ ElementComm*` | 跨组 RDMA 发送前暂存 A 的对称区。组内 UDMA 直接读取原始 A。 |
| `ptrTxScaleA` | `__gm__ ElementComm*` | 仅跨组 RDMA 的 MXFP8 路径使用，暂存与 A 对应的缩放因子。 |
| `ptrRecvA` | `__gm__ ElementA*` | 按缓冲槽及来源卡划分的接收区。每槽预留 `RankSize − 1` 个分片，本卡行块直接从 `ptrSourceA` 读取。 |
| `ptrB` | `__gm__ ElementB*` | 本卡完整权重 B，列主序 `[localK × RankSize, N]`。 |
| `ptrC` | `__gm__ ElementC*` | 本卡输出 C，行主序 `[m / RankSize, N]`，即样例中的 `[M, N]`。 |
| `ptrReady` | `GM_ADDR` | 接收窗口的跨卡就绪标记区地址。 |
| `ptrReadyValues` | `__gm__ uint32_t*` | 跨组 RDMA 通知使用的标记值数组，按跨组对端和槽号索引。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `decltype(tla::MakeLayoutFromTag(Catlass::layout::RowMajor(0U, 0U, 0U)))` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `scales` | `ScaleParams` | MXFP8 路径保存 A 的源和接收缩放因子、B 的缩放因子及其布局。BF16 路径为空。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 使用 MXFP8 别名交换 A 和缩放因子，再按窗口计算。
using Kernel = Catccos::DGemm::Kernel::Ascend950MxFp8AllToAllMatmul<
    BlockMmad, BlockComm, CommScheduler>;

Kernel op;
op(params);
```

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h#L56)

直接依赖　[分层全卡同步](../../comm/kernel/ascend950_hierarchical_barrier.md) · [分层完成通知](../../comm/tile/tile_hierarchical_ready.md)

## 约束说明

- `m` 须能被 RankSize 整除，`N` 须为 16 的倍数。MXFP8 路径要求 `localK` 是 64 的倍数。
- 完整归约长度为 `localK × RankSize`。`BlockComm_` 使用单字节元素，传输偏移按字节计算。
- 支持 2 至 32 卡，可分为一组或两组等规模的卡，每组至多 16 卡。仅启用 UDMA 时限一组。
- `windowRows` 为 256 的正整数倍，`requestedSlots` 至少为 2。对称区起始地址按 512 字节对齐。
- 启用多块缩放分组（`L1_SCALE_FACTOR_K > 1`）时，`localK` 须为 `L1_TILE_K × L1_SCALE_FACTOR_K` 的整数倍。
