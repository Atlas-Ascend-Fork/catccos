# AllGather MatMul （可选通信后端）

[English](../../../../en/api/dgemm/kernel/allgather_matmul_with_local_optional_backend.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

AllGather MatMul 算子的 Kernel 层实现，适用于 Atlas A2 / Atlas A3 平台。典型场景为 Dense 模型。通过所选通信后端聚集 A，先计算本卡行块，再将其他来源的乘积写入 C。

## 类模板概述

[`AllGatherMatmul`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L30) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L191) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class PrologueB_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
    class CommBackend_, uint32_t WORKSPACE_STAGES_>
class AllGatherMatmul {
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
| `PrologueB_` | `class` | 在矩阵乘前补齐权重 B。传 void 时直接读取原始 B。 |
| `BlockMmad_` | `class` | 执行单个矩阵乘块，定义输入输出类型、布局与分块形状。 |
| `BlockComm_` | `class` | 执行一个通信块的数据搬运，规定源和目的元素类型及搬运方式。 |
| `BlockMmadScheduler_` | `class` | 将矩阵乘块分配给计算核，确定每个块的坐标和边界。 |
| `BlockCommScheduler_` | `class` | 将通信块分配给各核，计算每个任务的对端卡号和块坐标。 |
| `CommBackend_` | `class` | 选择 AllGather 使用的通信后端，提供初始化参数和通信方法。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

SHMEM 样例通过 `ToUnderlyingArguments` 构造 `Params`。HCCL 样例在 Device 端直接构造 `Params`，由 `Arch::HcclComm` 获取通信组信息和窗口地址。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L131)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L116)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是本卡贡献的行数，K 是公共维度，N 是输出列数。AllGather 后共有 `RankSize × M` 行。 |
| `rankIdx` | `uint32_t` | Host 记录的本卡编号。Device 通过 `CommBackend::GetRankIdx` 查询实际编号。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 左矩阵 A 的首地址。 |
| `ptrB` | `GM_ADDR` | 本卡权重矩阵 B 的首地址。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`，按来源卡号排列。 |
| `ptrWB` | `GM_ADDR` | 在计算前补齐权重 B 所用的工作区地址。 |
| `ptrSymmetric` | `GM_ADDR` | SHMEM 后端的对称区基址，用于构造 `backendParams`。HCCL 样例从通信窗口取得对端地址。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp#L70)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`commInterval`、`ptrA`、`ptrB`、`ptrC`、`ptrWB`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `layoutWB` | `LayoutWB` | B 工作区的形状和步长，用于计算块的地址偏移。 |
| `blockCommParams` | `BlockCommParams` | 传给通信块的配置，决定块内数据的搬运方式和粒度。 |
| `commSchedulerParams` | `CommSchedulerParams` | 按数据块和卡号分配任务时使用的调度参数。 |
| `backendParams` | `BackendParams` | SHMEM 路径传入对称区基址。HCCL 路径传入 `mc2InitTiling`、`mc2CcTiling` 和 `segmentSize`。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 通过所选后端聚集 A，得到各来源的矩阵乘结果。
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmul<
    void, BlockMmad, BlockAllGather, BlockMmadScheduler, BlockScheduler, CommBackend, 2>;

Kernel op;
op(params);
```

- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp#L78)
- [`allgather_matmul_optional_backend/allgather_matmul_shmem`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/allgather_matmul_device.h#L84)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- `CommBackend_` 与参数来源须一致。使用 SHMEM 时传入对称区，使用 HCCL 时在 Device 端从通信上下文取得窗口和卡号。
