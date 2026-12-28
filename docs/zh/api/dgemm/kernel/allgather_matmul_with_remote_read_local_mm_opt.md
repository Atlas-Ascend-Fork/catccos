# AllGather MatMul （远端读取与本地矩阵乘）

[English](../../../../en/api/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。直接计算本卡贡献的行块，同时从其他卡读取 A，按来源卡号填充 C 的其余行块。

## 类模板概述

[`AllGatherMatmulWithRemoteReadLocalMmOpt`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L30) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L162) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockLocalCopy_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_>
class AllGatherMatmulWithRemoteReadLocalMmOpt {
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
| `BlockLocalCopy_` | `class` | 搬运本卡的数据块，指定本地源、目的布局和拷贝粒度。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadScheduler_` | `class` | 将矩阵乘块分配给计算核，确定每个块的坐标和边界。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L121)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L105)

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
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_remote_read_local_mm_opt.hpp#L56)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | 左矩阵 A 的首地址。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重矩阵 B 的首地址。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `__gm__ ElementC*` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `localCopyParams` | `BlockLocalCopyParams` | 本卡数据拷贝的搬运参数。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 本地矩阵乘与远端读并行，随后计算远端行块。
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmulWithRemoteReadLocalMmOpt<
    BlockMmad, BlockLocalCopy, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

Kernel op;
op(params);
```

- [`allgather_matmul_remote_read`](../../../../../examples/allgather_matmul_remote_read/README.md) · [`allgather_matmul_remote_read_device.h`](../../../../../examples/allgather_matmul_remote_read/allgather_matmul_remote_read_device.h#L93)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- `ptrSymmetric` 起始区域暂存本卡 A，后续区域存放聚集的行块。容量需覆盖这两部分，且所有卡使用相同偏移。
