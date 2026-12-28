# MXFP8 MatMul AllToAll (Slice M)

[English](../../../../en/api/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 MXFP8 MatMul AllToAll。沿 M 轴切分乘积，各目标按来源顺序拼接行块。当前 MXFP8 样例实例化的是[沿 N 切分的模板](ascend950_matmul_alltoall_mx_slice_n.md)。

## 类模板概述

[`MatmulAllToAllMxSliceM`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L47) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L209) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class MatmulAllToAllMxSliceM {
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

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L154)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L136)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。本卡乘积形状为 `[M, N]`。M 须能被 RankSize 整除，每个目标分得 `M / RankSize` 行。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数。窗口行数为 commInterval × L1_TILE_M。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrMxScaleA` | `GM_ADDR` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `ptrMxScaleB` | `GM_ADDR` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `ptrD` | `GM_ADDR` | 输出 D，形状为 `[M, N]`。每个来源提供 `M / RankSize` 行，按来源卡号拼接。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。用于构造 `blockCommSchedulerParams`。当前路径按核号分配来源卡。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。保留字段。当前 UDMA 路径根据每轮有效行数和分片列数确定搬运范围。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。转换时构造临时 Tile 参数，当前路径未将该值传给 Device 搬运块。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_matmul_alltoall_mx_slice_m.hpp#L84)

与上表同名、同类型的字段沿用相同含义，包括 `rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `DistGemmCoord` | `[m, n, k, rank]`，四维，每维 `uint32_t`。由 Host 转换为 `[M / RankSize, N, K, RankSize]`。首维是发往单个目标的行数，末维是总卡数。 |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `layoutMxScaleA` | `LayoutMxScaleA` | A 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `layoutMxScaleB` | `LayoutMxScaleB` | B 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrD` | `__gm__ ElementD*` | 输出 D，形状为 `[M, N]`。每个来源提供 `M / RankSize` 行，按来源卡号拼接。 |
| `layoutD` | `LayoutC` | 输出 D 的形状和步长，用于计算块的地址偏移。 |
| `layoutTagComm` | `LayoutTagComm` | 输出 D 的布局标记，供计算和通信阶段定位各来源行块。 |
| `blockCommSchedulerParams` | `BlockCommSchedulerParams` | 保留由 `commCoreSplit` 转换的配置。当前 AIV 直接按核号处理对端分片。 |

## 调用示例

以下为 Device 端片段，假设已定义块组件和调度器，并备好 `Kernel::Params` 类型的 `params`。这里采用两个工作区槽。

```cpp
// 按行分发 MX 矩阵乘结果，保留列宽 N。
using Kernel = Catccos::DGemm::Kernel::MatmulAllToAllMxSliceM<
    BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, 2>;

Kernel op;
op(params);
```

直接依赖　[分布式行主序布局](../../layout/dist_matrix.md)

## 约束说明

- `M` 须能被 RankSize 整除。每个目标接收 `M / RankSize` 行，输出区按 `[M, N]` 分配。
- `ptrMxScaleA` 和 `ptrMxScaleB` 均须有效。沿 K 轴每 32 个元素对应一个缩放因子，按各自的 MX 布局存放。
