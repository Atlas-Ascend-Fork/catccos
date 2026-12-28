# QuantMatmul AllToAll

[English](../../../../en/api/dgemm/kernel/ascend950_quant_matmul_alltoall.md)

> [代码位置](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 功能说明

Ascend 950PR&950DT 系列产品上的 QuantMatmul AllToAll。各卡对本地输入做矩阵乘，沿 N 轴均分结果，再按来源卡号沿 M 轴拼接。每轮最多处理 `commInterval × L1_TILE_M` 行。

[查看两卡数据布局与分轮流水](../../../design/pipeline.md)

## 类模板概述

[`QuantMatmulAllToAll`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L361) 是类模板，无显式基类。[`operator()`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L501) 对 `AscendC::AIC`（矩阵计算）与 `AscendC::AIV`（通信及向量处理）分别特化。

```cpp
namespace Catccos::DGemm::Kernel {

template <class BlockMmad_, class BlockMmadScheduler_, class BlockComm_, class CommScheduler_, bool IsQuantized_>
class QuantMatmulAllToAll {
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
| `BlockMmad_` | `class` | 计算目标卡对应的列块。本卡列块直写 Y，其他列块写入当前发送槽。 |
| `BlockMmadScheduler_` | `class` | 按 M 方向的当前窗口给各 AIC 分配矩阵乘任务。 |
| `BlockComm_` | `class` | 将发送槽中的远端列块写入目标卡的 Y。组内使用 UDMA PUT，跨组使用 RDMA PUT。 |
| `CommScheduler_` | `class` | 为每个目标分配一个 AIV 并选择传输方式。本卡目标无需发起数据搬运。 |
| `IsQuantized_` | `bool` | 为 true 时使用带分组缩放因子的 MX 矩阵乘，为 false 时走 BF16 路径。 |
| `CORE_TYPE` | `int32_t = g_coreType` | 属于 `operator()`。按执行核类型选择计算或通信路径。 |

### 对称区容量辅助类型

`QuantMatmulAllToAll::SymLayout` 在 Host 侧统一计算对称区布局。`SlotCount` 是槽位数，`TxBytes` 是发送区字节数，`YBytes` 是输出区字节数，`ReadyBytes` 是 Ready 标记区字节数，`ProdPeerDoneBytes` 是 AIC 生产进度区字节数，`TotalBytes` 返回完整布局所需容量。

### Kernel 参数

Host 传入 `Arguments`，Device 入口读取 `params`。参数转换见 [`ToUnderlyingArguments`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L449)。

### Host · [`Arguments`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L401)

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `problemShape` | `GemmCoord` | `[m, n, k]`，三维，每维 `uint32_t`。本卡输入行数 M、切分前的输出列数 N 和矩阵乘公共维度 K。 |
| `rankIdx` | `uint32_t` | 当前卡在通信组中的编号，范围为 0 至 RankSize − 1。 |
| `rankSize` | `uint32_t` | 参与本次通信的总卡数，即 RankSize。 |
| `ranksPerNode` | `uint32_t` | 每个节点的卡数，用于区分同机和跨机对端，需与编译时的通信组大小一致。 |
| `aicNum` | `uint32_t` | 参与矩阵乘的 AIC 数，用于确定每个对端分片需等待的生产进度。 |
| `commInterval` | `uint32_t` | 每轮沿 M 维处理的 L1 块数。窗口最多容纳 commInterval × L1_TILE_M 行。 |
| `laneNum` | `uint32_t` | 每个网络对端使用的数据 QP 数，取 1 到 4，需与通信初始化配置匹配。 |
| `epoch` | `uint32_t` | 同一次调用各卡使用相同编号，与绝对轮次共同标识当前发送槽的数据。 |
| `ptrA` | `GM_ADDR` | 本卡左矩阵 A 的地址，逻辑形状为 M × K。 |
| `ptrB` | `GM_ADDR` | 权重 B 在本卡的地址，逻辑形状为 K × N。 |
| `ptrAScale` | `GM_ADDR` | 仅 MX 路径读取。A 的每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `ptrBScale` | `GM_ADDR` | 仅 MX 路径读取。B 的每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `ptrY` | `GM_ADDR` | 输出地址字段。转换为 Params 时，实际地址按 ptrSymmetric 和发送槽大小重新计算。 |
| `ptrSymmetric` | `GM_ADDR` | 对称内存基址，依次存放发送槽、输出 Y、Ready 标记及各计算核的生产进度。 |

### Device · [`Params`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L418)

与上表同名、同类型的字段沿用相同含义，包括 `problemShape`、`rankIdx`、`rankSize`、`ranksPerNode`、`aicNum`、`laneNum`、`epoch`。

| 字段 | 类型及默认值 | 含义 |
| --- | --- | --- |
| `h` | `uint32_t` | 每轮最大发送行数，由 commInterval × L1_TILE_M 计算。 |
| `targetOrder` | `uint32_t[SymLayout::MAX_PEERS]` | Host 预先排好的 AIC 计算顺序，先跨组目标，再同组其他卡，最后本卡。 |
| `ptrA` | `__gm__ ElementA*` | 本卡左矩阵 A 的地址，逻辑形状为 M × K。 |
| `layoutA` | `LayoutA` | 左矩阵 A 的形状和步长，用于计算块的地址偏移。 |
| `ptrB` | `__gm__ ElementB*` | 权重 B 在本卡的地址，逻辑形状为 K × N。 |
| `layoutB` | `LayoutB` | 权重 B 的形状和步长，用于计算块的地址偏移。 |
| `ptrAScale` | `__gm__ ElementMxScaleA*` | 仅 MX 路径读取。A 的每行沿 K 轴每 32 个值共用一个缩放因子。 |
| `layoutAScale` | `LayoutMxScaleA` | A 的分组缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrBScale` | `__gm__ ElementMxScaleB*` | 仅 MX 路径读取。B 的每列沿 K 轴每 32 个值共用一个缩放因子。 |
| `layoutBScale` | `LayoutMxScaleB` | B 的分组缩放因子的形状和步长，用于计算块的地址偏移。 |
| `ptrY` | `__gm__ ElementY*` | 对称区内输出 Y 的实际写入地址，按来源卡和绝对行号定位接收分片。 |
| `layoutY` | `LayoutY` | 输出 Y 的行主序布局，形状为 (M × RankSize) × (N / RankSize)。 |
| `txBase` | `__gm__ uint8_t*` | 对称区起点，按发送槽和目标定位结果块。单轮用一个槽，多轮用两个槽交替发送。 |
| `readyWorkspace` | `GM_ADDR` | 存放各来源卡 Ready 标记的对称工作区。 |
| `prodPeerDone` | `__gm__ volatile uint64_t*` | 按发送槽、目标卡和 AIC 索引的进度表。值包含调用编号和绝对轮次，每个 AIV 等待本目标的所有 AIC 完成。 |

## 调用示例

以下为 Device 端片段，沿用样例的组件类型和配置。`params` 为已构造的 `Kernel::Params`。

```cpp
// 选择 MX 矩阵乘，按列分发结果并将本卡列块直接写入 Y。
using Kernel = Catccos::DGemm::Kernel::QuantMatmulAllToAll<
    BlockMmad, BlockMmadScheduler, BlockComm, CommScheduler, true>;

Kernel op;
op(params);
```

- [`ascend950_quant_matmul_alltoall`](../../../../../examples/ascend950_quant_matmul_alltoall/README.md) · [`ascend950_quant_matmul_alltoall_device.h`](../../../../../examples/ascend950_quant_matmul_alltoall/ascend950_quant_matmul_alltoall_device.h#L79)

直接依赖　[分层完成通知](../../comm/tile/tile_hierarchical_ready.md)

## 约束说明

- `N` 须能被 RankSize 整除，`N / RankSize` 须为矩阵乘块宽的整数倍。`K` 是 32 的倍数，`commInterval` 大于 0。
- 样例支持 2 至 32 卡，每组最多 16 卡。`laneNum` 为 1 至 4，须与 SHMEM 的 QP 配置一致，单 QP 的每轮分片不超过 256 MiB。
- 通信块的源和目标元素类型均须为 `uint8_t`。
- [`GetWorkspaceSize`](../../../../../include/catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp#L444) 返回 0。发送槽、输出 Y 和完成标记由同一块对称内存提供，容量见 [`SymLayout::TotalBytes`](../../../../../examples/ascend950_quant_matmul_alltoall/main.cpp#L462)。
