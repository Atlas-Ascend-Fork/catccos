# AllGather MatMul （可选通信后端）

[English](../../../../en/api/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 AllGather MatMul。SHMEM 样例通过 MTE PUT 将本卡 A 写入各卡对称区。HCCL 样例调用 CCU AllGather，把各卡 A 收集到本卡工作区。两种路径均按来源顺序写出结果。

## 类模板概述

[`Ascend950AllGatherMatmulWithLocalOptionalBackend`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L47) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L219) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <
    class BlockMmad_, class BlockAllGather_, class BlockScheduler_, class BlockAllGatherScheduler_,
    uint32_t WORKSPACE_STAGES_, class CommBackend_>
class Ascend950AllGatherMatmulWithLocalOptionalBackend {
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
| `BlockAllGather_` | `class` | SHMEM 路径使用的搬运块。HCCL 路径直接调用通信后端的 `AllGather`。 |
| `BlockScheduler_` | `class` | 按计算问题的形状分配矩阵乘任务，给出各核处理的块坐标。 |
| `BlockAllGatherScheduler_` | `class` | 为 SHMEM 路径划分行块和目标卡。HCCL 路径由集合通信接口调度。 |
| `WORKSPACE_STAGES_` | `uint32_t` | 工作区轮换使用的缓冲槽数。相隔该轮数的任务复用同一槽。 |
| `CommBackend_` | `class` | `Arch::ShmemComm` 提供对端地址和跨卡同步，`Arch::Ascend950HcommComm` 提供 FP16 集合通信。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### Kernel 参数

SHMEM 样例通过 `ToUnderlyingArguments` 构造 `Params`。HCCL 自定义算子在 Device 端直接构造 `Params`，用 `backendParams` 传入通信上下文所需的配置，`ptrSymmetric` 置空。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L170)。

#### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L154)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。M 是每卡贡献的行数，K 是公共维度，N 是本卡输出列数。 |
| `rankIdx` | `uint32_t` | SHMEM 路径使用本卡编号。HCCL 样例直接构造 `Params` 时此字段填 0，集合通信由 HCCL 上下文确定参与者。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数，乘以一个 L1 块的行数得到每轮行数。 |
| `ptrA` | `GM_ADDR` | 本卡输入 A，形状为 `[M, K]`。每轮沿 M 轴贡献一段连续行。 |
| `ptrB` | `GM_ADDR` | 本卡权重 B，形状为 `[K, N]`，不参与 AllGather。 |
| `ptrC` | `GM_ADDR` | 输出 C，形状为 `[RankSize × M, N]`。第 i 个行块对应来源 i 的 A 与本卡 B 的乘积。 |
| `ptrSymmetric` | `GM_ADDR` | SHMEM 对称区基址，按缓冲槽和来源卡存放 A 的行块。 |
| `commCoreSplit` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。沿数据分块和卡号两个方向分配的核数。 |
| `commBlockShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。一个通信块的行数和列数，决定任务划分粒度。 |
| `commTileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。通信块内一次 Tile 搬运的行数和列数。 |

#### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp#L80)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`commInterval`、`ptrSymmetric`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `ptrA` | `__gm__ ElementA*` | 本卡输入 A，形状为 `[M, K]`。每轮沿 M 轴贡献一段连续行。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 本卡权重 B，形状为 `[K, N]`，不参与 AllGather。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrC` | `__gm__ ElementC*` | 输出 C，形状为 `[RankSize × M, N]`。第 i 个行块对应来源 i 的 A 与本卡 B 的乘积。 |
| `layoutC` | `LayoutC` | 结果矩阵 C 的形状和步长，用于计算块的地址偏移。 |
| `layoutGatherSrc` | `LayoutGatherSrc` | 聚集前的输入分片的形状和步长，用于计算块的地址偏移。 |
| `backendParams` | `BackendParams` | SHMEM 路径从 `ptrSymmetric` 构造。HCCL 路径传入 tiling 数据、通信配置偏移、工作区和总卡数。 |
| `allGatherParams` | `BlockAllGatherParams` | AllGather 通信块使用的搬运参数。 |
| `commParams` | `BlockCommParams` | 通信调度器的参数，用于分配分片和选择目标卡。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 选定后端后，在同一轮中处理各卡的 A 分片。
using Kernel = Catccos::DGemm::Kernel::Ascend950AllGatherMatmulWithLocalOptionalBackend<
    BlockMmad, BlockAllGather, BlockMmadScheduler, BlockScheduler, 2, CommBackend>;

Kernel op;
op(params);
```

- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp#L78)
- [`allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/README.md) · [`ascend950_allgather_matmul_shmem_device.h`](../../../../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/ascend950_allgather_matmul_shmem_device.h#L79)

## 约束说明

- 每卡的 A 均为 `[M, K]`，本卡 B 为 `[K, N]`。按 `[RankSize × M, N]` 分配输出。
- `CommBackend_` 与参数来源须一致。使用 SHMEM 时传入对称区，使用 HCCL 时在 Device 端从通信上下文取得窗口和卡号。
