# CommBlock （RDMA 搬运）

[English](../../../../en/api/comm/block/comm_block_rdma_copy.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block_rdma_copy.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 源码

[`comm_block_rdma_copy.hpp` L54](../../../../../include/catccos/comm/block/comm_block_rdma_copy.hpp#L54) · `Catccos::Comm::Block`

## 功能说明

调用 RDMA Tile 搬运一个连续数据块。若行数为 0，直接返回。使用仓内 `TileRemoteCopy` 的 RDMA 特化时，提交后会等待对端 QP 0 完成。

适用算子　RDMA AllGather MatMul　·　模型类型　通用

**继承关系** 以 `AtlasA2CommRdmaCopy` 为策略的 [`CommBlock`](comm_block.md) 偏特化。无显式基类。

## 函数原型

```cpp
template <uint32_t UB_STAGES_, class SrcType_, class DstType_, class TileRemoteCopy_>
class CommBlock<AtlasA2CommRdmaCopy<UB_STAGES_>, SrcType_, DstType_, TileRemoteCopy_> {
public:
    void operator()(
        AscendC::GlobalTensor<ElementSrc> const& gmSrc, LayoutSrc const& layoutSrc,
        AscendC::GlobalTensor<ElementDst> const& gmDst, LayoutDst const& layoutDst,
        MatrixCoord const& actualCommBlockShape, uint32_t rankIdx);
};
```

## 参数说明

### 模板参数

### [`CommBlock`](../../../../../include/catccos/comm/block/comm_block_rdma_copy.hpp#L33)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `UB_STAGES_` | `uint32_t` | UB 中循环使用的缓冲槽数。 |
| `SrcType_` | `class` | 源张量类型，描述元素与布局。 |
| `DstType_` | `class` | 目标张量类型，描述元素与布局。 |
| `TileRemoteCopy_` | `class` | 单个 Tile 的远端读写实现，决定搬运方向。 |

### 搬运参数

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `gmSrc` | `AscendC::GlobalTensor<ElementSrc> const&` | 输入张量在当前块的起点。 |
| `layoutSrc` | `LayoutSrc const&` | 源矩阵布局。RDMA Tile 使用源行步长计算连续搬运长度。 |
| `gmDst` | `AscendC::GlobalTensor<ElementDst> const&` | 输出张量在当前块的起点。 |
| `layoutDst` | `LayoutDst const&` | 目标布局。仓内 RDMA Tile 未读取该参数，目标区须可连续容纳完整数据。 |
| `actualCommBlockShape` | `MatrixCoord const&` | 逻辑形状 `[行数, 列数]`（二维，每维 `uint32_t`）。RDMA Tile 按 `行数 × 源行步长` 个元素传输，含行尾填充。 |
| `rankIdx` | `uint32_t` | 本次通信访问的对端卡号。 |

## 约束说明

RDMA Tile 按源行步长连续传输，含行尾填充。目标区须容纳整个连续区间。

## 调用示例

```cpp
// RDMA AllGather MatMul 从指定卡搬运包含填充的完整行。
blockCopy(gmSrc, layoutSrc, gmDst, layoutDst, actualCommBlockShape, rankIdx);
```

引用此文件　[通信块模板入口](comm_block.md)
