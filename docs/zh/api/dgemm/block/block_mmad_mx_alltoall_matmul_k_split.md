# BlockMmadMxAllToAllMatmulKSplit / BlockMmadBf16AllToAllMatmulKSplit

[English](../../../../en/api/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.md)

> [代码位置](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

AllToAll MatMul 算子的 Block 层 K 维分片乘加实现，适用于 Ascend 950PR&950DT 系列产品 平台。

适用算子　AllToAll MatMul Split K　·　模型类型　Dense

**继承关系** `BlockMmadMxAllToAllMatmulKSplit` 是独立的类模板，无显式基类。`BlockMmadBf16AllToAllMatmulKSplit<BaseMmad>` 公开继承 `BaseMmad`，用基类处理 BF16 乘加。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`GetSourceTensor`](#getsourcetensor) | 从连续区或分卡列表中取所选来源的张量。 |
| [`SourceRank`](#sourcerank) | 取得当前 K 分片所属的来源卡。 |
| [`SourceKOffset`](#sourcekoffset) | 将逻辑 K 索引换算为对应来源卡在完整 K 维上的物理偏移。 |
| [`BlockMmadMxAllToAllMatmulKSplit::InvalidateCachedA`](#blockmmadmxalltoallmatmulksplitinvalidatecacheda) | 启用 L1 常驻时，清除 A 的缓存地址和坐标，下次计算时重新加载。 |
| [`BlockMmadMxAllToAllMatmulKSplit::RestoreStatus`](#blockmmadmxalltoallmatmulksplitrestorestatus) | 清除 A、B 的缓存标记，并将两组 MX 缩放因子的 L1 缓冲区索引归零。 |
| [`BlockMmadMxAllToAllMatmulKSplit`](#blockmmadmxalltoallmatmulksplit) | 为 MX 数据和缩放因子分配核内缓冲区，初始化流水事件。 |
| [`BlockMmadMxAllToAllMatmulKSplit::operator()`](#blockmmadmxalltoallmatmulksplitoperator) | 用当前来源的 K 分片更新矩阵乘结果，按开关决定是否初始化和写回。 |
| [`BlockMmadBf16AllToAllMatmulKSplit`](#blockmmadbf16alltoallmatmulksplit) | 用当前核资源初始化 BF16 分片计算的基础矩阵乘对象。 |
| [`BlockMmadBf16AllToAllMatmulKSplit::operator()`](#blockmmadbf16alltoallmatmulksplitoperator) | 按来源卡遍历 K 分片，用 FP32 累加，并在全部分片计算完毕后一次写回 BF16 结果。 |

## 模板参数

### [`BlockMmadMxAllToAllMatmulKSplit`](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L73)

```cpp
template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_ = void,
    class TileCopy_ = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        typename DispatchPolicy_::ArchTag, ElementA_, Catlass::layout::RowMajor, ElementB_, Catlass::layout::RowMajor,
        float8_e8m0_t, decltype(tla::MakeMxScaleLayout<float8_e8m0_t, Catlass::layout::RowMajor, false>(0U, 0U)),
        float8_e8m0_t, decltype(tla::MakeMxScaleLayout<float8_e8m0_t, Catlass::layout::RowMajor, true>(0U, 0U)),
        ElementC_, Catlass::layout::RowMajor, ElementBias_>,
    class TileMmad_ = Catlass::Gemm::Tile::TileMmadTla<
        typename DispatchPolicy_::ArchTag, ElementA_, typename TileCopy_::LayoutTagL1A>>
struct BlockMmadMxAllToAllMatmulKSplit;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DispatchPolicy_` | `class` | 选择架构、流水级数和实现特化的策略类型。 |
| `L1TileShape_` | `class` | L1 分块的 `[M, N, K]`。K 须为 64 的倍数。 |
| `L0TileShape_` | `class` | L0 分块的 `[M, N, K]`。M、N 与 L1 一致，K 须为 64 的倍数且不大于 L1 分块的 K。 |
| `ElementA_` | `class` | 左矩阵 A 的类型。 |
| `ElementB_` | `class` | 右矩阵 B 的类型。 |
| `ElementC_` | `class` | 矩阵乘结果 C 的类型。 |
| `ElementBias_` | `class = void` | 偏置元素类型，默认 `void`。是否启用偏置取决于 `TileCopy_::HAS_BIAS`。 |
| `TileCopy_` | `class`，默认使用上方 `PackedMxTileCopyTla` | 单个计算块的搬运实现，指定输入和结果经过的存储层级。 |
| `TileMmad_` | `class = Catlass::Gemm::Tile::TileMmadTla< typename DispatchPolicy_::ArchTag, ElementA_, typename TileCopy_::LayoutTagL1A>` | 执行一次矩阵乘加的 Tile 模板。 |

### [`BlockMmadBf16AllToAllMatmulKSplit`](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L754)

```cpp
template <class BaseMmad>
class BlockMmadBf16AllToAllMatmulKSplit : public BaseMmad { /* 成员见下文 */ };
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `BaseMmad` | `class` | 基础矩阵乘实现。须启用 UnitFlag，关闭偏置和 L1 常驻，使用 FP32 累加。A、B 的 L1 缓冲级数须相等且至少为 2。 |

## 接口说明

### `GetSourceTensor`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L38](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L38) · [L44](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L44)

### 功能说明

从连续区或分卡列表中取所选来源的张量。

### 函数原型

```cpp
template <class Element>
CATLASS_DEVICE auto GetSourceTensor(
    AscendC::GlobalTensor<Element>& contiguous, uint32_t rank, uint64_t rankElements);
template <class Sources>
CATLASS_DEVICE auto GetSourceTensor(Sources& sources, uint32_t rank, uint64_t rankElements);
```

### 参数说明

`Element` 是连续张量的元素类型，`Sources` 是分卡访问对象类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `contiguous` | `AscendC::GlobalTensor<Element>&` | 按来源卡连续存放的 GM 张量，返回偏移为 `rank × rankElements` 的视图。 |
| `rank` | `uint32_t` | 当前分片来源卡的编号。 |
| `rankElements` | `uint64_t` | 每个来源分片占用的元素数。 |
| `sources` | `Sources&` | 提供按卡寻址方法的对象。该重载返回 `sources.ForRank(rank, rankElements)`。 |

### 约束说明

连续存储时 `rankElements` 是每张卡占用的元素数。分卡存储的对象须实现 `ForRank`。

### 调用示例

```cpp
// 取得当前来源卡的 A 分片。
auto part = Catccos::DGemm::Block::GetSourceTensor(gmAStage, rank, rankElements);
```

### `SourceRank`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L50](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L50) · [L56](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L56)

### 功能说明

取得当前 K 分片所属的来源卡。

### 函数原型

```cpp
template <class Element>
CATLASS_DEVICE uint32_t SourceRank(AscendC::GlobalTensor<Element>&, uint32_t index);
template <class Sources>
CATLASS_DEVICE uint32_t SourceRank(Sources& sources, uint32_t index);
```

### 参数说明

`Element` 是连续张量的元素类型，`Sources` 为来源映射对象类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| （未使用） | `AscendC::GlobalTensor<Element>&` | 保留的重载参数，函数体未按名称访问它。 |
| `index` | `uint32_t` | 来源分片的逻辑序号。连续存储时直接返回该序号，否则返回 `sources.SourceRank(index)`。 |
| `sources` | `Sources&` | 通过 `SourceRank` 将逻辑分片号映射为来源卡编号的对象。 |

### 约束说明

`index` 为有效的逻辑来源编号。分卡对象须实现 `SourceRank`。

### 调用示例

```cpp
// 在分片乘加前找出真实来源卡。
auto src = Catccos::DGemm::Block::SourceRank(gmAStage, index);
```

### `SourceKOffset`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L62](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L62) · [L68](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L68)

### 功能说明

将逻辑 K 索引换算为对应来源卡在完整 K 维上的物理偏移。

连续存储时返回 `index`。给定来源映射时，返回 `SourceRank(sources, index / localK) × localK + index % localK`。

### 函数原型

```cpp
template <class Element>
CATLASS_DEVICE uint32_t SourceKOffset(AscendC::GlobalTensor<Element>&, uint32_t index, uint32_t);
template <class Sources>
CATLASS_DEVICE uint32_t SourceKOffset(Sources& sources, uint32_t index, uint32_t localK);
```

### 参数说明

`Element` 是连续张量的元素类型，`Sources` 为来源映射对象类型。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| （未使用） | `AscendC::GlobalTensor<Element>&` | 保留的重载参数，函数体未按名称访问它。 |
| `index` | `uint32_t` | 完整 K 维上的逻辑索引，包含分片内的偏移。 |
| （未使用） | `uint32_t` | 保留的重载参数，函数体未按名称访问它。 |
| `sources` | `Sources&` | 通过 `SourceRank` 将逻辑分片号映射为来源卡编号的对象。 |
| `localK` | `uint32_t` | 每个来源分片的有效 K 维长度。映射缩放因子时改用分片的缩放组数。该值须大于 0。 |

### 约束说明

采用映射表时 `localK` 须大于 0。对 MX 缩放因子传每卡的分组数。

### 调用示例

```cpp
// 把 A 的逻辑 K 位置换算为 B 中的对应行。
auto rowB = Catccos::DGemm::Block::SourceKOffset(gmAStage, index, localK);
```

### `BlockMmadMxAllToAllMatmulKSplit::InvalidateCachedA`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L185](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L185)

### 功能说明

启用 L1 常驻时，清除 A 的缓存地址和坐标，下次计算时重新加载。

### 函数原型

```cpp
CATLASS_DEVICE void InvalidateCachedA();
```

### 参数说明

无显式参数。

### 约束说明

启用 A 常驻且相同地址的内容已替换时调用。数据可读性须由生产者另行保证。

### 调用示例

```cpp
// 接收槽轮换后，避免继续使用上一轮的 A。
blockMmad.InvalidateCachedA();
```

### `BlockMmadMxAllToAllMatmulKSplit::RestoreStatus`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L196](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L196)

### 功能说明

清除 A、B 的缓存标记，并将两组 MX 缩放因子的 L1 缓冲区索引归零。

### 函数原型

```cpp
CATLASS_DEVICE void RestoreStatus();
```

### 参数说明

无显式参数。

### 约束说明

仅重置复用状态，不能用作跨核或跨卡同步。

### 调用示例

```cpp
// 切换到另一组矩阵和缩放因子前清除缓存记录。
blockMmad.RestoreStatus();
```

### `BlockMmadMxAllToAllMatmulKSplit`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L208](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L208)

### 功能说明

为 MX 数据和缩放因子分配核内缓冲区，初始化流水事件。

### 函数原型

```cpp
CATLASS_DEVICE BlockMmadMxAllToAllMatmulKSplit(
    Catlass::Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |
| `l1BufAddrStart` | `uint32_t = 0` | 本核 L1 缓冲区起始偏移，以字节为单位。 |

### 约束说明

计算块使用当前核的 `resource`，各级缓冲区须容纳配置的分块和流水级数。

### 调用示例

```cpp
// 在计算循环前，用设备配置选定的 BlockMmadMxAllToAllMatmulKSplit 类型初始化核内资源。
BlockMmad blockMmad(resource);
```

### `BlockMmadMxAllToAllMatmulKSplit::operator()`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L304](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L304)

### 功能说明

用当前来源的 K 分片更新矩阵乘结果，按开关决定是否初始化和写回。

### 函数原型

```cpp
template <
    class TensorB, class TensorC, class TensorMxScaleB, class TensorBias = Catlass::EmptyClass,
    class SourcesA, class SourcesScaleA>
CATLASS_DEVICE void operator()(
    SourcesA& gmAStage, SourcesScaleA& gmMxScaleAStage, TensorB& tensorB, TensorC& tensorC,
    GemmCoord const& actualShape, uint32_t blockMOffset, uint32_t commRows, uint32_t localK,
    int64_t alignedLocalK, uint32_t localScaleK, uint32_t alignedLocalScaleK,
    TensorMxScaleB const& tensorMxScaleB, TensorBias const& tensorBias = {},
    bool initAccumulator = true, bool storeResult = true, bool finalMmad = true);
```

### 参数说明

`TensorB`、`TensorC`、`TensorMxScaleB` 分别描述右矩阵、输出与右矩阵的缩放张量。`TensorBias` 默认为 `Catlass::EmptyClass`。`SourcesA` 与 `SourcesScaleA` 提供各来源的 A 和缩放因子。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmAStage` | `SourcesA&` | 当前通信缓冲槽中各来源卡的 A 分片。 |
| `gmMxScaleAStage` | `SourcesScaleA&` | 当前通信缓冲槽中各 A 分片对应的 MX 缩放因子。 |
| `tensorB` | `TensorB&` | 右矩阵 B 的当前输入块。 |
| `tensorC` | `TensorC&` | 输出矩阵 C 的写回位置。 |
| `actualShape` | `GemmCoord const&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `blockMOffset` | `uint32_t` | 当前计算块沿 M 维的行偏移。 |
| `commRows` | `uint32_t` | 每个来源分片在当前通信缓冲槽中占用的行数。 |
| `localK` | `uint32_t` | 每个来源分片的有效 K 维长度，须大于 0。 |
| `alignedLocalK` | `int64_t` | A 分片补齐后的行步长，以元素为单位。 |
| `localScaleK` | `uint32_t` | 每个来源分片沿 K 维的有效 MX 缩放组数。 |
| `alignedLocalScaleK` | `uint32_t` | 补齐后的缩放组数。相邻来源的缩放区起点相距 `commRows × alignedLocalScaleK` 个缩放元素。 |
| `tensorMxScaleB` | `TensorMxScaleB const&` | 右矩阵 B 的 MX 缩放因子。 |
| `tensorBias` | `TensorBias const& = {}` | 偏置输入，按输出列参与加法。 |
| `initAccumulator` | `bool = true` | 是否在当前分片开始时初始化累加器。 |
| `storeResult` | `bool = true` | 为 `true` 时将 L0C 中的累加结果写回 `tensorC`。 |
| `finalMmad` | `bool = true` | 标记最后一个乘加分片。启用 `ENABLE_UNIT_FLAG` 时，仅该分片的最后一条 MMAD 使用 `0b11`，其余使用 `0b10`。 |

### 约束说明

`localK` 为正。每个来源的有效 K 长度和接收缓冲区的实际步长须与分片配置一致。

### 调用示例

```cpp
// 使用 MX 缩放因子累加当前来源的 K 分片。
blockMmad(
    gmAStage, gmMxScaleAStage, tensorB, tensorC, actualShape, blockMOffset, commRows, localK,
    alignedLocalK, localScaleK, alignedLocalScaleK, tensorMxScaleB, tensorBias, initAccumulator,
    storeResult, finalMmad);
```

### `BlockMmadBf16AllToAllMatmulKSplit`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L770](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L770)

### 功能说明

用当前核资源初始化 BF16 分片计算的基础矩阵乘对象。

### 函数原型

```cpp
CATLASS_DEVICE explicit BlockMmadBf16AllToAllMatmulKSplit(Catlass::Arch::Resource<ArchTag>& resource);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `resource` | `Catlass::Arch::Resource<ArchTag>&` | 当前核可用的 UB、L1 和流水资源。 |

### 约束说明

计算块使用当前核的 `resource`，各级缓冲区须容纳配置的分块和流水级数。

### 调用示例

```cpp
// 在计算循环前，用设备配置选定的 BlockMmadBf16AllToAllMatmulKSplit 类型初始化核内资源。
BlockMmad blockMmad(resource);
```

### `BlockMmadBf16AllToAllMatmulKSplit::operator()`

**源码** [`block_mmad_mx_alltoall_matmul_k_split.hpp` L775](../../../../../include/catccos/dgemm/block/block_mmad_mx_alltoall_matmul_k_split.hpp#L775)

### 功能说明

按来源卡遍历 K 分片，用 FP32 累加，并在全部分片计算完毕后一次写回 BF16 结果。`shape.k()` 应为 `localK` 的整数倍。

### 函数原型

```cpp
template <class TensorB, class TensorC, class SourcesA>
CATLASS_DEVICE void operator()(
    SourcesA& recvA, TensorB& tensorB, TensorC& tensorC, const Catlass::GemmCoord& shape,
    uint32_t row, uint32_t recvRows, uint32_t localK);
```

### 参数说明

`TensorB` 和 `TensorC` 是右矩阵及输出的张量类型，`SourcesA` 表示接收的左矩阵分片。

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `recvA` | `SourcesA&` | 当前来源的接收区数据。 |
| `tensorB` | `TensorB&` | 右矩阵 B 的当前输入块。 |
| `tensorC` | `TensorC&` | 输出矩阵 C 的写回位置。 |
| `shape` | `const Catlass::GemmCoord&` | `[m, n, k]`，三维，每维 `uint32_t`。本次实际处理的各维长度，最后一块可以小于满块。 |
| `row` | `uint32_t` | 当前块在接收区中的起始行。 |
| `recvRows` | `uint32_t` | 每个来源分片在当前接收区中占用的行数。 |
| `localK` | `uint32_t` | 每个来源分片的有效 K 维长度，须大于 0。 |

### 约束说明

`localK` 为正。每个来源的有效 K 长度和接收缓冲区的实际步长须与分片配置一致。

### 调用示例

```cpp
// 遍历 BF16 接收分片并写回累加结果。
blockMmad(recvA, tensorB, tensorC, shape, row, recvRows, localK);
```

## 样例与源码

- [`ascend950_alltoall_matmul_fused`](../../../../../examples/ascend950_alltoall_matmul_fused/README.md) · [`ascend950_alltoall_matmul_fused_device.h`](../../../../../examples/ascend950_alltoall_matmul_fused/ascend950_alltoall_matmul_fused_device.h)
- [`ascend950_mxfp8_alltoall_matmul_split_k_urma`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/README.md) · [`ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h`](../../../../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/ascend950_mxfp8_alltoall_matmul_split_k_urma_device.h)
