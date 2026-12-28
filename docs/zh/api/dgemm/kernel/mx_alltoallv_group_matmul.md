# MX AllToAllV Grouped MatMul

[English](../../../../en/api/dgemm/kernel/mx_alltoallv_group_matmul.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

MX AllToAllV Grouped MatMul 算子的 Kernel 层实现，适用于 Ascend 950PR&950DT 系列产品 平台。典型场景为 MoE 模型。按专家的 Token 分布交换量化输入及其 MX 缩放因子，再用本卡专家权重执行分组矩阵乘。

## 类模板概述

[`MxAllToAllVGroupedMatmulTla`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L29) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L221) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class ProblemShape_, class BlockMmad_, class BlockComm_, class BlockScaleComm_, class BlockMmadScheduler_,
    class BlockCommScheduler_, uint32_t WORKSPACE_STAGES_>
class MxAllToAllVGroupedMatmulTla {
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
| `ProblemShape_` | `class` | 描述分组矩阵乘的维度、专家分布和各卡 Token 数。 |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockScaleComm_` | `class` | 为专家分组数据搬运对应的 MX 缩放因子。 |
| `BlockMmadScheduler_` | `class` | 将矩阵乘块分配给计算核，确定每个块的坐标和边界。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L151)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L132)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `gemmShape` | `Catlass::GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。本卡矩阵乘问题的 M、N、K，专家分组信息另行传入。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `epSize` | `uint32_t` | 专家并行组的卡数，与专家总数共同决定每卡的专家数。 |
| `expertNum` | `uint32_t` | 专家并行组中的专家总数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 本地专家的计算结果。先按本地专家分组，每组内按来源卡号排列。 |
| `ptrMxScaleA` | `GM_ADDR` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `ptrMxScaleB` | `GM_ADDR` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `ptrLocalTokensPerExpert` | `GM_ADDR` | 本卡发往各全局专家的 Token 数，按专家编号排列，决定输入分片的行偏移。 |
| `ptrGlobalTokensPerLocalExpert` | `GM_ADDR` | 本地各专家从各来源接收的 Token 数。首维为来源卡号，次维为本地专家编号。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/mx_alltoallv_group_matmul.hpp#L68)

与上表同名、同类型的字段沿用相同含义，包括 `commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `ProblemShape` | 由矩阵形状、卡号、专家数和各卡 Token 数表构造的分组计算问题。 |
| `scaleProblemShape` | `ProblemShape` | 与专家数据分片相对应的缩放因子形状和分组信息。 |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `__gm__ ElementC*` | 本地专家的计算结果。先按本地专家分组，每组内按来源卡号排列。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | 左矩阵 A 的 MX 分组缩放因子地址。 |
| `layoutMxScaleA` | `LayoutMxScaleA` | A 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | 权重矩阵 B 的 MX 分组缩放因子地址。 |
| `layoutMxScaleB` | `LayoutMxScaleB` | B 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `tagA` | `LayoutTagA` | 矩阵 A 的布局标记，供构造张量视图和定位分片使用。 |
| `tagB` | `LayoutTagB` | 矩阵 B 的布局标记，供构造张量视图和定位分片使用。 |
| `tagMxScaleA` | `LayoutTagMxScaleA` | 矩阵 A 的 MX 缩放因子的布局标记，供构造张量视图和定位分片使用。 |
| `syncMmadFinish` | `GM_ADDR` | 记录矩阵乘完成进度的标记区，用于协调计算与通信。 |
| `syncCommFinish` | `GM_ADDR` | 记录通信完成进度的标记区，供等待方确认当前数据块已就绪。 |
| `syncScaleMmadFinish` | `GM_ADDR` | 缩放因子对应的计算完成进度标记区。 |
| `syncScaleCommFinish` | `GM_ADDR` | 缩放因子通信完成的进度标记区。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `blockScaleCommParams` | `BlockScaleCommParams` | 搬运 MX 缩放因子时使用的通信块配置。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 按相同的专家路由收集 Token 和缩放因子，再做分组计算。
using Kernel = Catccos::DGemm::Kernel::MxAllToAllVGroupedMatmulTla<
    ProblemShape, BlockMmad, BlockCommAllGather, BlockCommAllGatherScale, BlockMmadScheduler,
    BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h#L100)
- [`ascend950_fp8_mx_alltoallv_grouped_matmul`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp8_mx_alltoallv_grouped_matmul_device.h`](../../../../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/ascend950_fp8_mx_alltoallv_grouped_matmul_device.h#L100)

直接依赖　[分布式行主序布局](../../layout/dist_matrix.md)

## 约束说明

- `epSize` 须为正且整除 `expertNum`。本卡的发送计数和各卡发往本地专家的接收计数须一致。
- `ptrMxScaleA` 和 `ptrMxScaleB` 均须有效。沿 K 轴每 32 个元素对应一个缩放因子，按各自的 MX 布局存放。
- 对称区需分别预留数据和缩放因子的传输区与同步标记。
