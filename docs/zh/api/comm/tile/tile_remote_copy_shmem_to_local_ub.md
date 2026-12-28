# TileRemoteCopyShmemToLocalUb

[English](../../../../en/api/comm/tile/tile_remote_copy_shmem_to_local_ub.md)

> [代码位置](../../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 源码

[`tile_remote_copy_shmem_to_local_ub.hpp` L22](../../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp#L22) · `Catccos::Comm::Tile`

## 功能说明

通用 Tile 层模板，从对端对称内存读取数据到本卡 UB。

适用算子　远端读取型通信　·　模型类型　通用

**继承关系** `TileRemoteCopyShmemToLocalUb` 是类模板。`operator()` 按实参推导本次使用的张量类型。无显式基类。

## 函数原型

```cpp
template <class ArchTag, class TensorOut_, class TensorIn_>
class TileRemoteCopyShmemToLocalUb {
public:
    template <class TensorOut, class TensorIn>
    void operator()(TensorOut& tensorOut, TensorIn& tensorIn, uint32_t rankId, AscendC::TEventID eventId);
};
```

## 参数说明

### 模板参数

### [`TileRemoteCopyShmemToLocalUb`](../../../../../include/catccos/comm/tile/tile_remote_copy_shmem_to_local_ub.hpp#L12)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `ArchTag` | `class` | 硬件架构标签，决定可用指令和搬运实现。 |
| `TensorOut_` | `class` | 本卡 UB 中的目标张量类型。 |
| `TensorIn_` | `class` | 对端对称内存中的源张量类型。 |

### 搬运参数

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tensorOut` | `TensorOut&` | 本卡 UB 中的目标张量，布局和当前坐标决定写入起点。 |
| `tensorIn` | `TensorIn&` | 对端对称内存中的源张量，形状给出搬运行数和每行元素数。 |
| `rankId` | `uint32_t` | 提供数据的来源卡号。 |
| `eventId` | `AscendC::TEventID` | 核内流水同步使用的事件编号。 |

## 约束说明

源和目标须提供二维形状、坐标及步长。按输入的行列数搬运，行步长以元素计。返回时请求可能还在执行，复用 UB 前须等搬运完成。

## 调用示例

```cpp
// 异步读取对端共享区，待搬运完成后再从 UB 消费。
tileCopy(ubOut, shmemIn, rankId, eventId);
```

引用此文件　[MatMul AllReduce（浅融合）](../../dgemm/kernel/matmul_allreduce_shallow_fusion.md) · [MatMul ReduceScatter（浅融合）](../../dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md)
