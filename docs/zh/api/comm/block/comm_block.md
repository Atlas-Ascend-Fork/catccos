# CommBlock

[English](../../../../en/api/comm/block/comm_block.md)

> [代码位置](../../../../../include/catccos/comm/block/comm_block.hpp) · [同目录接口](README.md) · [CATCCOS API 列表](../../README.md)

## 源码

[`comm_block.hpp` L19](../../../../../include/catccos/comm/block/comm_block.hpp#L19) · `Catccos::Comm::Block`

## 功能说明

通用 Block 层模板，根据通信策略选择对应的搬运实现。

适用算子　AllGather MatMul、QuantMatmul AllToAll 等　·　模型类型　通用

先选择[通信策略](../comm_dispatch_policy.md)，再按特化传入张量和分块类型。

**继承关系** `CommBlock` 是类模板。第一个参数选择通信策略，`Args...` 按对应特化补充源类型、目标类型等配置。无显式基类。

## 函数原型

```cpp
template <class DispatchPolicy, class... Args>
class CommBlock;
```

## 参数说明

### 模板参数

[`CommBlock`](../../../../../include/catccos/comm/block/comm_block.hpp#L19)

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `DispatchPolicy` | `class` | 选择架构、流水级数和实现特化的策略类型。 |
| `Args` | `class...` | 特化所需的张量和 Tile 类型，按声明顺序传入。 |

## 约束说明

`DispatchPolicy` 与后续类型参数必须匹配某一 [搬运特化](comm_block_remote_copy.md)。未匹配时，主模板的静态检查会拒绝实例化。

## 调用示例

```cpp
// AllGather MatMul 为矩阵 A 选择跨卡搬运块。
using CommDispatchPolicy = Catccos::Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;
using BlockComm = Catccos::Comm::Block::CommBlock<
    CommDispatchPolicy, RemoteSrcType, RemoteDstType, void, TileRemoteCopy, TileScheduler>;
```

## 样例与源码

- [`allgather_matmul`](../../../../../examples/allgather_matmul/README.md) · [`allgather_matmul_device.h`](../../../../../examples/allgather_matmul/allgather_matmul_device.h)
- [`allgather_matmul_dequant`](../../../../../examples/allgather_matmul_dequant/README.md) · [`allgather_matmul_dequant_device.h`](../../../../../examples/allgather_matmul_dequant/allgather_matmul_dequant_device.h)
- [`allgather_matmul_dequant_bias`](../../../../../examples/allgather_matmul_dequant_bias/README.md) · [`allgather_matmul_dequant_bias_device.h`](../../../../../examples/allgather_matmul_dequant_bias/allgather_matmul_dequant_bias_device.h)
- [`allgather_matmul_optional_backend/allgather_matmul_hccl`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/README.md) · [`all_gather_matmul_hccl.cpp`](../../../../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/op_kernel/all_gather_matmul_hccl.cpp)

更多调用场景见[算子清单](../../../operators.md)。

直接依赖　[共享区读入本地](comm_block_to_local_mem.md) · [写入共享区](comm_block_to_share_mem.md) · [远端块搬运](comm_block_remote_copy.md) · [分层块搬运](comm_block_hierarchical_copy.md) · [远端数据拆分](comm_block_remote_chunk_copy.md) · [本地块搬运](comm_block_local_copy.md) · [RDMA 块搬运](comm_block_rdma_copy.md)
