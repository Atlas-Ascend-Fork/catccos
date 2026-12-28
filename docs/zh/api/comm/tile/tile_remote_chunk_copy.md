# TileRemoteChunkCopy

[English](../../../../en/api/comm/tile/tile_remote_chunk_copy.md)

> [代码位置](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 源码

[`tile_remote_chunk_copy.hpp` L23](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L23) · [L31](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L31) · `Catccos::Comm::Tile`

## 功能说明

Dispatch GMM Dequant SwiGLU 算子的 Tile 层双输出搬运实现，适用于 Atlas A2 / Atlas A3 平台。

适用算子　Dispatch GMM Dequant SwiGLU　·　模型类型　MoE

该特化组合一次 GM 到 UB 的读取和两路 UB 到 GM 的写回。实际调度由[双输出搬运块](../block/comm_block_remote_chunk_copy.md)完成。

**继承关系** `TileRemoteChunkCopy` 按方向和链路选择偏特化。`Params` 是 `ParamsBase<IsDynamic>` 的别名。`CopyGmToUbC`、`CopyUbToGmD0` 和 `CopyUbToGmD1` 是三个搬运类型的别名。无显式基类。

## 函数原型

```cpp
template <
    class ArchTag, bool IsDynamic_, class SrcType_, class Dst0Type_, class Dst1UbType_, class Dst1Type_,
    class TileShape_, detail::CopyDirect CopyDirect_, detail::CopyTransport CopyTransport_>
struct TileRemoteChunkCopy;

template <
    class ArchTag, bool IsDynamic_, class SrcType_, class Dst0Type_, class Dst1UbType_, class Dst1Type_,
    class TileShape_>
struct TileRemoteChunkCopy<
    ArchTag, IsDynamic_, SrcType_, Dst0Type_, Dst1UbType_, Dst1Type_, TileShape_, detail::CopyDirect::Get,
    detail::CopyTransport::Mte>;
```

## 参数说明

### 模板参数

[`TileRemoteChunkCopy`](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L23)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `IsDynamic_` | `bool` | 为 true 时从运行参数读取形状，为 false 时使用编译期形状。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `Dst0Type_` | `class` | 第一路输出的元素类型和矩阵布局。 |
| `Dst1UbType_` | `class` | 第二路输出写回前在 UB 中的元素类型和布局。 |
| `Dst1Type_` | `class` | 第二路输出的元素类型和向量布局。 |
| `TileShape_` | `class` | 单次 Tile 搬运的静态形状。 |
| `CopyDirect_` | `detail::CopyDirect` | 此特化取 `CopyDirect::Get`。调用方需提供已定位的源数据块。 |
| `CopyTransport_` | `detail::CopyTransport` | 此特化取 `CopyTransport::Mte`。 |

### 运行参数

`Params::TileShape()` 返回单个 Tile 的行列数。静态配置从 `TileShape_::ToCoord()` 取得形状，动态配置从下面的 `tileShape` 字段读取。

#### [`ParamsBase<true>`](../../../../../include/catccos/comm/tile/tile_remote_chunk_copy.hpp#L68)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tileShape` | `MatrixCoord` | `[row, column]`，二维，每维 `uint32_t`。满块的逻辑形状，边界处需按剩余元素裁剪。 |

## 约束说明

使用 `Get` 和 `Mte` 的组合。第二路在 UB 为行主序，在 GM 为向量布局。该类型提供搬运组件，分块循环由通信块执行。

## 调用示例

```cpp
// Dispatch GMM Dequant SwiGLU 同时取回量化数据和逐 Token 缩放因子。
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteChunkCopy<
    ArchTag, true, RemoteSrcType, RemoteDstType, RemotePerTokenScaleUbType,
    RemotePerTokenScaleType, void, Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
TileRemoteCopy::Params tileParams{commTileShape};
```

## 样例与源码

- [`dispatch_gmm_dequant_swiglu`](../../../../../examples/dispatch_gmm_dequant_swiglu/README.md) · [`dispatch_gmm_dequant_swiglu_device.h`](../../../../../examples/dispatch_gmm_dequant_swiglu/dispatch_gmm_dequant_swiglu_device.h)

直接依赖　[UB 写回 GM](copy_ub_to_gm.md)
