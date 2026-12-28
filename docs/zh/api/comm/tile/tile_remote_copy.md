# TileRemoteCopy

[English](../../../../en/api/comm/tile/tile_remote_copy.md)

> [代码位置](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 概述

指定源和目的张量的布局、有效范围与对端卡号。

适用算子　AllGather MatMul、跨卡 Tile 拷贝　·　模型类型　通用

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`TileRemoteCopy`](#tileremotecopy) | 组合读写方向和通信方式，选择单个 Tile 的跨卡搬运实现。 |
| [`TileRemoteCopy · Get / Mte`](#tileremotecopy-get-mte) | 从对端读取到本卡，经 UB 按行列范围搬运。 |
| [`TileRemoteCopy · Put / Mte`](#tileremotecopy-put-mte) | 从本卡写入对端，经 UB 按行列范围搬运。 |
| [`TileRemoteCopy · Get / Rdma`](#tileremotecopy-get-rdma) | 从对端读取到本卡，通过 RoCE 传输后等待 QP 0 完成。 |
| [`TileRemoteCopy · Put / Rdma`](#tileremotecopy-put-rdma) | 从本卡写入对端，通过 RoCE 传输后等待 QP 0 完成。 |
| [`TileRemoteCopy · Get / Udma`](#tileremotecopy-get-udma) | 从对端读取到本卡，异步提交 UDMA 请求，由调用方等待完成。 |
| [`TileRemoteCopy · Put / Udma`](#tileremotecopy-put-udma) | 从本卡写入对端，异步提交 UDMA 请求，由调用方等待完成。 |

### TileRemoteCopy · 4 个成员接口

| 接口名 | 描述 |
| --- | --- |
| [`ParamsBase<false>`](#tileremotecopy-paramsbase-false) | 将编译期 Tile 形状转换成行列坐标。 |
| [`ParamsBase<false>::TileShape()`](#tileremotecopy-paramsbase-false-tileshape) | 获取模板中设定的 Tile 行列数。 |
| [`ParamsBase<true>`](#tileremotecopy-paramsbase-true) | 保存调用时指定的二维 Tile 形状。 |
| [`ParamsBase<true>::TileShape()`](#tileremotecopy-paramsbase-true-tileshape) | 获取运行时设置的 Tile 行列数。 |

## `TileRemoteCopy`

**源码** [`tile_remote_copy.hpp` L29](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L29) · [L49](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L49) · 模板结构体 · `Catccos::Comm::Tile`

### 功能说明

组合读写方向和通信方式，选择单个 Tile 的跨卡搬运实现。

**继承关系** 类模板，无显式基类。以 `Get` 或 `Put` 搭配 `Mte`、`Rdma` 或 `Udma` 选择六个偏特化。各特化的 `Params` 是 `ParamsBase<IsDynamic>` 的别名。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_,
    detail::CopyDirect CopyDirect_,
    detail::CopyTransport CopyTransport_>
struct TileRemoteCopy;
```

### 参数说明

### 输入 选择源与目标类型、分块形状、Get 或 Put 以及传输方式。调用时传入张量、布局、有效形状和对端卡号

**模板参数**

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `ArchTag` | `class` | 目标芯片架构的类型标签。 |
| `IsDynamic_` | `bool` | 选择静态或动态的 Params。实际传输大小由 operator() 的 copyShape 和布局决定。 |
| `SrcType_` | `class` | 源张量类型，提供 Element 和 Layout。 |
| `DstType_` | `class` | 目的张量类型，提供 Element 和 Layout。当前两个布局入参均声明为 LayoutDst const&。 |
| `TileShape_` | `class` | 静态 Tile 形状类型。ToCoord() 返回 [Tile 行数, Tile 列数]（2 维，每维 uint32_t）。 |
| `CopyDirect_` | `detail::CopyDirect` | Get 从对端读到本卡，Put 从本卡写到对端。 |
| `CopyTransport_` | `detail::CopyTransport` | Mte 处理二维 Tile，Rdma 和 Udma 按源行步长连续传输。 |

### 输出 得到可调用的搬运对象。operator() 返回 void，数据写入本卡或对端的目标缓冲区

### 约束说明

从六个偏特化中选择一个并默认构造。源、目标布局均须兼容函数原型中的 `LayoutDst`。

### 调用示例

**AllGather MatMul** · 编译期选择向对端写入 A 的 Tile 实现

AllGather 中每张卡主动把自己的 A 分片送给其他卡。下方配置的对象由 CommBlock 在遍历各个 Tile 时调用。

```cpp
// 源和目标都保存 A。运行时指定实际 Tile 大小，因此静态形状位置用 void。
using TileRemoteCopy = Catccos::Comm::Tile::TileRemoteCopy<
    ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void,
    Catccos::detail::CopyDirect::Put,     // 本卡主动写对端。
    Catccos::detail::CopyTransport::Mte>; // 使用 MTE，经 UB 完成搬运。
```

**源码位置** [选择搬运实现 L74](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L74) · [通信块调用 L153](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L153)

**相关接口** [`TileRemoteCopy · Get / Mte`](#tileremotecopy-get-mte)、[`TileRemoteCopy · Put / Mte`](#tileremotecopy-put-mte)、[`TileRemoteCopy · Get / Rdma`](#tileremotecopy-get-rdma)、[`TileRemoteCopy · Put / Rdma`](#tileremotecopy-put-rdma)、[`TileRemoteCopy · Get / Udma`](#tileremotecopy-get-udma)、[`TileRemoteCopy · Put / Udma`](#tileremotecopy-put-udma)、[`CopyDirect`](../../../../../include/catccos/detail/remote_copy_type.hpp#L17)、[`CopyTransport`](../../../../../include/catccos/detail/remote_copy_type.hpp#L18)

## TileRemoteCopy ParamsBase false

**源码** [`tile_remote_copy.hpp` L54](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L54) · [L57](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L57) · 参数结构体 · `Catccos::Comm::Tile::TileRemoteCopy`

### 功能说明

将编译期 Tile 形状转换成行列坐标。

**继承关系** 嵌套模板 `ParamsBase` 的显式特化，无显式基类。

### 函数原型

```cpp
template <>
struct ParamsBase<false> {
    // 默认构造。
    ParamsBase();
};
```

### 参数说明

### 输入 无运行时参数，使用 TileShape_

### 输出 `IsDynamic_ = false` 时，`Params` 是 `ParamsBase<false>` 的别名。`TileShape()` 返回二维 `MatrixCoord`，两个分量分别为 `[Tile 行数, Tile 列数]`，类型均为 `uint32_t`

### 约束说明

静态模式下 `TileShape_` 必须提供 `ToCoord()`，不能传 `void`。

此处以 `Get / Mte` 为例，其他五个偏特化各自定义了相同用途的 `Params`。

### 调用示例

```cpp
// TileCopy 为固定 Tile 形状的搬运特化。
TileCopy::Params params{};
```

## TileRemoteCopy ParamsBase false TileShape

**源码** [`tile_remote_copy.hpp` L60](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L60) · `Catccos::Comm::Tile::TileRemoteCopy`

### 功能说明

获取模板中设定的 Tile 行列数。

### 函数原型

```cpp
static MatrixCoord TileShape();
```

### 参数说明

### 输入 无显式参数。通过 TileShape_::ToCoord() 构造

### 输出 返回 MatrixCoord [Tile 行数, Tile 列数]（2 维，每维 uint32_t）。表示配置的分块大小。实际搬运范围由 copyShape 和布局决定

### 约束说明

只适用于静态 Tile。返回的是满块形状，尾块大小在调用时单独传入。

### 调用示例

```cpp
// 在编译期配置的满块基础上调度搬运。
auto tile = TileCopy::Params::TileShape();
```

**相关接口** [`ParamsBase<false>`](#tileremotecopy-paramsbase-false)

## TileRemoteCopy ParamsBase true

**源码** [`tile_remote_copy.hpp` L63](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L63) · [L68](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L68) · [L71](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L71) · 参数结构体 · `Catccos::Comm::Tile::TileRemoteCopy`

### 功能说明

保存调用时指定的二维 Tile 形状。

**继承关系** 嵌套模板 `ParamsBase` 的显式特化，无显式基类。

### 函数原型

```cpp
template <>
struct ParamsBase<true> {
    // 默认构造后先设置 tileShape。
    ParamsBase();
    // 保存传入的形状。
    ParamsBase(MatrixCoord tileShape_);
};
```

### 参数说明

### 输入 二维 Tile 的行列数

| 名称 | 类型 | 含义与取值 |
| --- | --- | --- |
| `tileShape_` | `MatrixCoord` | [Tile 行数, Tile 列数]（2 维，每维 uint32_t）。指定一次搬运的分块大小，尾块的实际范围由 copyShape 给出。 |

### 输出 `IsDynamic_ = true` 时，`Params` 是 `ParamsBase<true>` 的别名。`TileShape()` 返回二维 `MatrixCoord`，两个分量分别为 `[Tile 行数, Tile 列数]`，类型均为 `uint32_t`

### 约束说明

动态模式须在调用 `TileShape()` 前设置有效的行列数。

此处以 `Get / Mte` 为例，其他五个偏特化各自定义了相同用途的 `Params`。

### 调用示例

```cpp
// 运行时指定每个 Tile 处理 16 行 128 列。
TileCopy::Params params{Catlass::MatrixCoord{16, 128}};
```

## TileRemoteCopy ParamsBase true TileShape

**源码** [`tile_remote_copy.hpp` L74](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L74) · `Catccos::Comm::Tile::TileRemoteCopy`

### 功能说明

获取运行时设置的 Tile 行列数。

### 函数原型

```cpp
MatrixCoord TileShape() const;
```

### 参数说明

### 输入 无显式参数。读取当前对象的 tileShape

### 输出 返回 MatrixCoord [Tile 行数, Tile 列数]（2 维，每维 uint32_t）。表示配置的分块大小。实际搬运范围由 copyShape 和布局决定

### 约束说明

只有动态配置才从对象中读取形状。行列数均须大于 0。

### 调用示例

```cpp
// 给 Tile 调度器传入当前搬运的分块大小。
auto tile = params.TileShape();
```

**相关接口** [`ParamsBase<true>`](#tileremotecopy-paramsbase-true)

## TileRemoteCopy Get Mte

**源码** [`tile_remote_copy.hpp` L37](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L37) · [L82](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L82) · 特化 · operator() · `Catccos::Comm::Tile`

### 功能说明

从对端读取到本卡，经 UB 按行列范围搬运。

**继承关系** `TileRemoteCopy` 的偏特化，无显式基类。通用类型参数见[主模板](#接口索引)。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Get, detail::CopyTransport::Mte> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### 参数说明

### 输入 源和目标张量、本次传输的范围、临时空间及对端编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | 输出 | 本卡目标 GM 视图。 |
| `dstLayout` | `LayoutDst const&` | 输入 | 目标布局，行步长表示相邻两行的元素距离。 |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入 | 用本卡对称地址和 peerIdx 定位对端源数据。 |
| `srcLayout` | `LayoutDst const&` | 输入 | 源布局，stride(0) 为以元素计的行步长。签名中该入参类型为 LayoutDst const&。 |
| `copyShape` | `MatrixCoord const&` | 输入 | [有效行数, 每行有效列数]（2 维，每维 uint32_t）。逐行搬运，每行只拷贝有效列。列数不能超过源和目标的行步长。 |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | 临时 | 容纳当前 Tile 的本卡 UB，常规路径要计入按 C0 对齐的每行填充。 |
| `copyEventId` | `uint32_t` | 输入 | MTE2 向 MTE3 交接时使用的硬件事件号。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号。本次从该卡读取数据。 |

### 输出 void。数据经 UB 写入本卡目标矩阵。MTE2_MTE3 事件只衔接本次读和写，调用方需在复用 UB 前确保写回结束

### 约束说明

对端的源地址须由 SHMEM 对称区映射。UB 槽写回完成后才能复用。

aclshmem_ptr 将源视图映射到对端。普通路径按 copyShape 指定的行数和列数读写，源和目标的行步长可以不同。当源类型为 AscendC::int4b_t 时使用专用行主序搬运。

### 调用示例

```cpp
// 从对端读取本卡计算需要的分片。
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
```

**相关接口** [`TileRemoteCopy`](#tileremotecopy-1)、[`TileRemoteCopy · Put / Mte`](#tileremotecopy-put-mte)

## TileRemoteCopy Put Mte

**源码** [`tile_remote_copy.hpp` L140](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L140) · [L185](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L185) · 特化 · operator() · `Catccos::Comm::Tile`

### 功能说明

从本卡写入对端，经 UB 按行列范围搬运。

**继承关系** `TileRemoteCopy` 的偏特化，无显式基类。通用类型参数见[主模板](#接口索引)。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Put, detail::CopyTransport::Mte> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### 参数说明

### 输入 源和目标张量、本次传输的范围、临时空间及对端编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | 输出 | 用于定位对端写入位置的对称 GM 视图，对端按相同偏移接收。 |
| `dstLayout` | `LayoutDst const&` | 输入 | 目标布局，行步长表示相邻两行的元素距离。 |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入 | 本卡待发送的源 GM 视图。 |
| `srcLayout` | `LayoutDst const&` | 输入 | 源布局，stride(0) 为以元素计的行步长。签名中该入参类型为 LayoutDst const&。 |
| `copyShape` | `MatrixCoord const&` | 输入 | [有效行数, 每行有效列数]（2 维，每维 uint32_t）。逐行搬运，每行只拷贝有效列。列数不能超过源和目标的行步长。 |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | 临时 | 容纳当前 Tile 的本卡 UB，常规路径要计入按 C0 对齐的每行填充。 |
| `copyEventId` | `uint32_t` | 输入 | MTE2 向 MTE3 交接时使用的硬件事件号。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号。本次向该卡写入数据。 |

### 输出 void。数据经 UB 写入对端目标矩阵。MTE2_MTE3 事件只衔接本次读和写，调用方需在复用 UB 前确保写回结束

### 约束说明

对端的目标地址须由 SHMEM 对称区映射。UB 槽写回完成后才能复用。

aclshmem_ptr 将目标视图映射到对端。普通路径按 copyShape 指定的行数和列数读写，源和目标的行步长可以不同。

### 调用示例

**AllGather MatMul** · AIV 将 A 的一个 Tile 写入对端接收槽

通信块先切出源和目标视图，再复用当前 UB 槽。Tile 接口先传目的视图，后传源视图，最后一个参数指定对端卡号。

```cpp
// 等上次 MTE3 写回完成，MTE2 才能覆盖这个 UB 槽。
auto eventId = copyEventIdList[ubListId];
AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);

// actualTileShape 为 [有效行数, 每行有效列数]。尾块只搬剩余的行和列。
tileRemoteCopy(gmTileDst, layoutTileDst, gmTileSrc, layoutTileSrc,
               actualTileShape, ubSList[ubListId], eventId, rankIdx);

// 记录本次写回的完成事件，留给下次复用该槽时等待。
AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
```

**源码位置** [通信块循环 L152](../../../../../include/catccos/comm/block/comm_block_remote_copy.hpp#L152) · [算子配置 L75](../../../../../examples/allgather_matmul/allgather_matmul_device.h#L75)

**相关接口** [`TileRemoteCopy`](#tileremotecopy)、[`TileRemoteCopy · Get / Mte`](#tileremotecopy-get-mte)

## TileRemoteCopy Get Rdma

**源码** [`tile_remote_copy.hpp` L224](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L224) · [L269](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L269) · 特化 · operator() · `Catccos::Comm::Tile`

### 功能说明

从对端读取到本卡，通过 RoCE 传输后等待 QP 0 完成。

**继承关系** `TileRemoteCopy` 的偏特化，无显式基类。通用类型参数见[主模板](#接口索引)。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Get, detail::CopyTransport::Rdma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### 参数说明

### 输入 源和目标张量、本次传输的范围、临时空间及对端编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | 输出 | 本卡目标 GM 视图。 |
| `dstLayout` | `LayoutDst const&` | 保留 | 当前实现未读取。目标区需能连续容纳完整传输长度。 |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入 | 用本卡对称地址和 peerIdx 定位对端源数据。 |
| `srcLayout` | `LayoutDst const&` | 输入 | 源布局，stride(0) 为以元素计的行步长。签名中该入参类型为 LayoutDst const&。 |
| `copyShape` | `MatrixCoord const&` | 输入 | [有效行数, 每行有效列数]（2 维，每维 uint32_t）。连续搬运的元素数为有效行数 × 源行步长。第 2 维不参与长度计算，行尾填充也会传输。 |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | 保留 | 没有使用此入参，改用 SHMEM 内部预留的 128 字节 UB。 |
| `copyEventId` | `uint32_t` | 保留 | 当前 RoCE 实现未使用该事件。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号。本次从该卡读取数据。 |

### 输出 void。数据由对端源区读入本卡 dstTensor。提交后调用 aclshmemx_roce_quiet 等待该对端的 QP 0 完成

### 约束说明

两端须能连续容纳源行步长覆盖的全部元素。调用在返回前等待该对端 QP 0 完成。

aclshmemx_roce_get_nbi 的传输字节数为 copyShape.row() × srcLayout.stride(0) × 源元素位数 ÷ 8。例如 copyShape 为 [2, 5]，源行步长为 8 个元素，每个元素 2 字节，实际传输 2 × 8 × 2 = 32 字节，含行尾填充。

### 调用示例

```cpp
// 从对端读取本卡计算需要的分片。
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Rdma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
```

**相关接口** [`TileRemoteCopy`](#tileremotecopy-1)、[`TileRemoteCopy · Put / Rdma`](#tileremotecopy-put-rdma)

## TileRemoteCopy Put Rdma

**源码** [`tile_remote_copy.hpp` L289](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L289) · [L334](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L334) · 特化 · operator() · `Catccos::Comm::Tile`

### 功能说明

从本卡写入对端，通过 RoCE 传输后等待 QP 0 完成。

**继承关系** `TileRemoteCopy` 的偏特化，无显式基类。通用类型参数见[主模板](#接口索引)。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Put, detail::CopyTransport::Rdma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### 参数说明

### 输入 源和目标张量、本次传输的范围、临时空间及对端编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | 输出 | 用于定位对端写入位置的对称 GM 视图，对端按相同偏移接收。 |
| `dstLayout` | `LayoutDst const&` | 保留 | 当前实现未读取。目标区需能连续容纳完整传输长度。 |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入 | 本卡待发送的源 GM 视图。 |
| `srcLayout` | `LayoutDst const&` | 输入 | 源布局，stride(0) 为以元素计的行步长。签名中该入参类型为 LayoutDst const&。 |
| `copyShape` | `MatrixCoord const&` | 输入 | [有效行数, 每行有效列数]（2 维，每维 uint32_t）。连续搬运的元素数为有效行数 × 源行步长。第 2 维不参与长度计算，行尾填充也会传输。 |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | 保留 | 没有使用此入参，改用 SHMEM 内部预留的 128 字节 UB。 |
| `copyEventId` | `uint32_t` | 保留 | 当前 RoCE 实现未使用该事件。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号。本次向该卡写入数据。 |

### 输出 void。数据从本卡 srcTensor 写向对端目标区。提交后调用 aclshmemx_roce_quiet 等待该对端的 QP 0 完成

### 约束说明

两端须能连续容纳源行步长覆盖的全部元素。调用在返回前等待该对端 QP 0 完成。

aclshmemx_roce_put_nbi 的传输字节数为 copyShape.row() × srcLayout.stride(0) × 源元素位数 ÷ 8。例如 copyShape 为 [2, 5]，源行步长为 8 个元素，每个元素 2 字节，实际传输 2 × 8 × 2 = 32 字节，含行尾填充。

### 调用示例

```cpp
// 将本卡已准备好的分片写入对端。
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Rdma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
```

**相关接口** [`TileRemoteCopy`](#tileremotecopy)、[`TileRemoteCopy · Get / Rdma`](#tileremotecopy-get-rdma)

## TileRemoteCopy Get Udma

**源码** [`tile_remote_copy.hpp` L354](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L354) · [L400](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L400) · 特化 · operator() · `Catccos::Comm::Tile`

### 功能说明

从对端读取到本卡，异步提交 UDMA 请求，由调用方等待完成。

**继承关系** `TileRemoteCopy` 的偏特化，无显式基类。通用类型参数见[主模板](#接口索引)。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Get, detail::CopyTransport::Udma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### 参数说明

### 输入 源和目标张量、本次传输的范围、临时空间及对端编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | 输出 | 本卡目标 GM 视图。 |
| `dstLayout` | `LayoutDst const&` | 保留 | 当前实现未读取。目标区需能连续容纳完整传输长度。 |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入 | 用本卡对称地址和 peerIdx 定位对端源数据。 |
| `srcLayout` | `LayoutDst const&` | 输入 | 源布局，stride(0) 为以元素计的行步长。签名中该入参类型为 LayoutDst const&。 |
| `copyShape` | `MatrixCoord const&` | 输入 | [有效行数, 每行有效列数]（2 维，每维 uint32_t）。连续搬运的元素数为有效行数 × 源行步长。第 2 维不参与长度计算，行尾填充也会传输。 |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | 临时 | 至少提供一段对齐、独占且无在途访问的 256 字节 WQE 工作区。 |
| `copyEventId` | `uint32_t` | 输入 | 传给 UDMA 非阻塞接口的事件号，在调用前须可用。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号。本次从该卡读取数据。 |

### 输出 void。数据由对端源区读入本卡 dstTensor。调用只提交请求，使用读回数据、复用发送区或发布完成标记前应由调用方对相应 peer 执行 quiet

### 约束说明

`tmpUb` 需提供独占、对齐的 256 字节 WQE 空间。使用 Get 结果或复用 Put 源区前，调用方须等待该对端 UDMA 完成。

aclshmemx_udma_get_nbi 的传输字节数为 copyShape.row() × srcLayout.stride(0) × 源元素位数 ÷ 8。例如 copyShape 为 [2, 5]，源行步长为 8 个元素，每个元素 2 字节，实际传输 2 × 8 × 2 = 32 字节，含行尾填充。

### 调用示例

```cpp
// 从对端读取本卡计算需要的分片。
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Udma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
aclshmemx_udma_quiet(peerIdx);
```

**相关接口** [`TileRemoteCopy`](#tileremotecopy-1)、[`TileRemoteCopy · Put / Udma`](#tileremotecopy-put-udma)

## TileRemoteCopy Put Udma

**源码** [`tile_remote_copy.hpp` L422](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L422) · [L468](../../../../../include/catccos/comm/tile/tile_remote_copy.hpp#L468) · 特化 · operator() · `Catccos::Comm::Tile`

### 功能说明

从本卡写入对端，异步提交 UDMA 请求，由调用方等待完成。

**继承关系** `TileRemoteCopy` 的偏特化，无显式基类。通用类型参数见[主模板](#接口索引)。

### 函数原型

```cpp
template <
    class ArchTag,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class TileShape_>
struct TileRemoteCopy<
    ArchTag, IsDynamic_, SrcType_, DstType_, TileShape_,
    detail::CopyDirect::Put, detail::CopyTransport::Udma> {
    void operator()(
        AscendC::GlobalTensor<ElementDst> const& dstTensor,
        LayoutDst const& dstLayout,
        AscendC::GlobalTensor<ElementSrc> const& srcTensor,
        LayoutDst const& srcLayout,
        MatrixCoord const& copyShape,
        AscendC::LocalTensor<ElementSrc> const& tmpUb,
        uint32_t copyEventId,
        uint32_t peerIdx);
};
```

### 参数说明

### 输入 源和目标张量、本次传输的范围、临时空间及对端编号

| 参数名 | 类型 | 方向 | 含义 |
| --- | --- | --- | --- |
| `dstTensor` | `AscendC::GlobalTensor<ElementDst> const&` | 输出 | 用于定位对端写入位置的对称 GM 视图，对端按相同偏移接收。 |
| `dstLayout` | `LayoutDst const&` | 保留 | 当前实现未读取。目标区需能连续容纳完整传输长度。 |
| `srcTensor` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入 | 本卡待发送的源 GM 视图。 |
| `srcLayout` | `LayoutDst const&` | 输入 | 源布局，stride(0) 为以元素计的行步长。签名中该入参类型为 LayoutDst const&。 |
| `copyShape` | `MatrixCoord const&` | 输入 | [有效行数, 每行有效列数]（2 维，每维 uint32_t）。连续搬运的元素数为有效行数 × 源行步长。第 2 维不参与长度计算，行尾填充也会传输。 |
| `tmpUb` | `AscendC::LocalTensor<ElementSrc> const&` | 临时 | 至少提供一段对齐、独占且无在途访问的 256 字节 WQE 工作区。 |
| `copyEventId` | `uint32_t` | 输入 | 传给 UDMA 非阻塞接口的事件号，在调用前须可用。 |
| `peerIdx` | `uint32_t` | 输入 | 对端的全局卡号。本次向该卡写入数据。 |

### 输出 void。数据从本卡 srcTensor 写向对端目标区。调用只提交请求，使用读回数据、复用发送区或发布完成标记前应由调用方对相应 peer 执行 quiet

### 约束说明

`tmpUb` 需提供独占、对齐的 256 字节 WQE 空间。使用 Get 结果或复用 Put 源区前，调用方须等待该对端 UDMA 完成。

aclshmemx_udma_put_nbi 的传输字节数为 copyShape.row() × srcLayout.stride(0) × 源元素位数 ÷ 8。例如 copyShape 为 [2, 5]，源行步长为 8 个元素，每个元素 2 字节，实际传输 2 × 8 × 2 = 32 字节，含行尾填充。

### 调用示例

```cpp
// 将本卡已准备好的分片写入对端。
using Copy = Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, SrcType, DstType, void,
    Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Udma>;
Copy copy;
copy(dstTensor, dstLayout, srcTensor, srcLayout, copyShape, tmpUb, copyEventId, peerIdx);
aclshmemx_udma_quiet(peerIdx);
```

**相关接口** [`TileRemoteCopy`](#tileremotecopy)、[`TileRemoteCopy · Get / Udma`](#tileremotecopy-get-udma)

## 样例与源码

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../../../operators.md)。

直接依赖　[INT4 行主序拷贝](copy_int4_rowmajor.md)
