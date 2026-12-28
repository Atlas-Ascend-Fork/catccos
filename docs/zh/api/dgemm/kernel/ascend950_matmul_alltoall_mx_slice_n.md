# MXFP8 MatMul AllToAll (Slice N)

[English](../../../../en/api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 MXFP8 MatMul AllToAll。沿 N 轴切分乘积。本卡列块由 AIC 直写 D，其他来源的列块由 AIV 通过 UDMA GET 读取。

## 类模板概述

[`MatmulAllToAllMxSliceN`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L58) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L222) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class MatmulAllToAllMxSliceN {
public:
    struct Params;

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);
};

} // namespace Catccos::DGemm::Kernel
```

### 模板参数

| 名称 | 类型及默认值 | 功能 |
| --- | --- | --- |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadScheduler_` | `class` | 将矩阵乘块分配给计算核，确定每个块的坐标和边界。 |
| `BlockCommScheduler_` | `class` | 提供通信调度参数类型。当前 UDMA 路径按核号直接选择来源卡。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L165)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L147)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。本卡乘积形状为 `[M, N]`。每个目标分得 `N / RankSize` 列，列数须为 `L1_TILE_N` 的整数倍。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrMxScaleA` | `GM_ADDR` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `ptrMxScaleB` | `GM_ADDR` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `ptrD` | `GM_ADDR` | 输出 D，形状为 `[RankSize × M, N / RankSize]`。按来源卡号拼接各卡提供的 M 行。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。用于构造 `blockCommSchedulerParams`。当前路径按核号分配来源卡。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。保留字段。当前 UDMA 路径根据每轮有效行数和分片列数确定搬运范围。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。转换时构造临时 Tile 参数，当前路径未将该值传给 Device 搬运块。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp#L95)

与上表同名、同类型的字段沿用相同含义，包括 `rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`，四维，每维 `uint32_t`。传入 `[M, N, K, RankSize]`。M 和 N 均保留切分前的值，末维是总卡数。 |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `layoutMxScaleA` | `LayoutMxScaleA` | A 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `layoutMxScaleB` | `LayoutMxScaleB` | B 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrD` | `__gm__ ElementD*` | 输出 D，形状为 `[RankSize × M, N / RankSize]`。按来源卡号拼接各卡提供的 M 行。 |
| `layoutD` | `LayoutC` | 输出 D 的形状和步长，用于计算块的地址偏移。 |
| `layoutTagComm` | `LayoutTagComm` | 输出 D 的布局标记，供计算和通信阶段定位各来源行块。 |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | 保留由 `commCoreSplit` 转换的配置。当前 AIV 直接按核号处理对端分片。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 按列分发 MX 矩阵乘结果，沿行拼接接收分片。
using Kernel = Catccos::DGemm::Kernel::MatmulAllToAllMxSliceN<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_mxfp8_matmul_alltoall`](../../../../../examples/ascend950_mxfp8_matmul_alltoall/README.md) · [`ascend950_mxfp8_matmul_alltoall_device.h`](../../../../../examples/ascend950_mxfp8_matmul_alltoall/ascend950_mxfp8_matmul_alltoall_device.h#L77)

直接依赖　[分布式行主序布局](../../layout/dist_matrix.md)

## 约束说明

- `N` 须能被 RankSize 整除，每卡的 `N / RankSize` 列须为 `L1_TILE_N` 的整数倍。输出按 `[RankSize × M, N / RankSize]` 分配。
- `ptrMxScaleA` 和 `ptrMxScaleB` 均须有效。沿 K 轴每 32 个元素对应一个缩放因子，按各自的 MX 布局存放。
