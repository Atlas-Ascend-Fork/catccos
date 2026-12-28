# AllGather MatMul （RDMA 写）

[English](../../../../en/api/dgemm/kernel/allgather_matmul_with_rdma_write.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。先把本卡 A 的当前行块拷入本地对称区，再用 RDMA 写入其他卡。各卡用聚集结果与本卡 B 相乘。

## 类模板概述

[`AllGatherMatmulWithRdmaWrite`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L31) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L158) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockRdmaWrite_, class BlockScheduler_,
    class BlockAllGatherScheduler_, uint32_t WORKSPACE_STAGES_>
class AllGatherMatmulWithRdmaWrite {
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
| `BlockAllGather_` | `class` | 执行 AllGather，按来源卡收集各卡的数据块。 |
| `BlockRdmaWrite_` | `class` | 通过 RDMA 将本卡分片写入对端接收区。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `BlockAllGatherScheduler_` | `class` | 为 AllGather 选择通信对象和待聚集的数据块。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L118)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L104)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrSymmetric` | `GM_ADDR` | 各卡按相同偏移访问的对称内存基址，用于存放通信数据。 |
| `commCoreSplit` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `Catlass::MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_rdma_write.hpp#L58)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `__gm__ ElementC*` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `allGatherParams` | `AllGatherParams` | AllGather 通信块使用的搬运参数。 |
| `commParams` | `BlockCommParams` | 通信调度器的参数，用于分配分片和选择目标卡。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 第一组 AIV 做本地拷贝，第二组 AIV 发起远端写。
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulWithRdmaWrite<
    BlockMmad, BlockAllGather, BlockRdmaWrite, BlockMmadScheduler, BlockAllGatherScheduler,
    WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_rdma`](../../../../../examples/allgather_matmul_rdma/README.md) · [`allgather_matmul_rdma_device.h`](../../../../../examples/allgather_matmul_rdma/allgather_matmul_rdma_device.h#L80)

直接依赖　[跨卡标记读写](../../arch/cross_rank_sync.md)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- 初始化 RDMA 通信。负责远端写的 AIV 按卡号分工，启动的核组数至少为 RankSize。
