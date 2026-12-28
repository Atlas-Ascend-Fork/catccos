# MXFP8 AllToAll MatMul Split K (Local Atomic Add)

[English](../../../../en/api/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.h) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 MXFP8 AllToAll MatMul。各来源贡献一个 K 分片，A 和对应的缩放因子通过 UDMA PUT 交换。本卡分片的乘积先写入 C，其余分片的乘积以 FP16 原子加累加到 C。

## 类模板概述

[`Ascend950AllToAllMatmulSplitKUrmaLocalAtomic`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.h#L35) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.h#L176) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockUdmaAllToAll_, class BlockUdmaAllToAllScale_, class BlockScheduler_,
    uint32_t WORKSPACE_STAGES_>
class Ascend950AllToAllMatmulSplitKUrmaLocalAtomic {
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
| `BlockUdmaAllToAll_` | `class` | 通过 UDMA 交换左矩阵 A 的数据分片。 |
| `BlockUdmaAllToAllScale_` | `class` | 通过 UDMA 交换与输入分片对应的 MX 缩放因子。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.h#L138)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.h#L123)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。传入 `[M, N, localK]`，其中 localK 是本卡 A 的列数。完整归约长度 `K = localK × RankSize`。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 本卡的 K 分片，形状为 `[M, localK]`，沿行均分给各目标卡。 |
| `ptrB` | `GM_ADDR` | 完整权重 B，逻辑形状为 `[K, N]`，按来源卡号定位 K 分片。 |
| `ptrMxScaleA` | `GM_ADDR` | 本卡 A 的 MX 缩放因子，每行沿 localK 轴每 32 个值一组。 |
| `ptrMxScaleB` | `GM_ADDR` | 完整权重 B 的 MX 缩放因子，每列沿完整 K 轴每 32 个值一组。 |
| `ptrC` | `GM_ADDR` | 本卡输出 C，形状为 `[M / RankSize, N]`，保留所有来源累加后的结果。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_alltoall_matmul_split_k_urma_local_atomic.h#L72)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | 本卡的 K 分片，形状为 `[M, localK]`，沿行均分给各目标卡。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 完整权重 B，逻辑形状为 `[K, N]`，按来源卡号定位 K 分片。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleA` | `__gm__ ElementMxScaleA*` | 本卡 A 的 MX 缩放因子，每行沿 localK 轴每 32 个值一组。 |
| `layoutMxScaleA` | `LayoutMxScaleA` | A 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrMxScaleB` | `__gm__ ElementMxScaleB*` | 完整权重 B 的 MX 缩放因子，每列沿完整 K 轴每 32 个值一组。 |
| `layoutMxScaleB` | `LayoutMxScaleB` | B 的 MX 缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `__gm__ ElementC*` | 本卡输出 C，形状为 `[M / RankSize, N]`，保留所有来源累加后的结果。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `layoutAllToAllSrc` | `LayoutAllToAllSrc` | AllToAll 源分片的形状和步长，用于计算块的地址偏移。 |
| `layoutAllToAllScaleSrc` | `LayoutAllToAllScaleSrc` | 每行含 `ceil(localK / 32)` 个缩放因子，行步长按偶数个因子对齐。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 将各远端 K 分段的乘积原子累加到本地输出。
using Kernel = Catccos::DGemm::Kernel::Ascend950AllToAllMatmulSplitKUrmaLocalAtomic<
    BlockMmad, BlockUdmaComm, BlockUdmaCommScale, BlockMmadScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`ascend950_mxfp8_alltoall_matmul_split_k_urma`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README.md) · [`ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h#L86)

## 约束说明

- `M` 须能被 RankSize 整除。样例要求 `localK` 是 K 方向块长和 512 的公倍数。
- 每个工作区槽占用两个跨核标记，须满足 `2 × WORKSPACE_STAGES_ ≤ Catlass::Arch::FFTS_MAX_FLAG + 1`。
