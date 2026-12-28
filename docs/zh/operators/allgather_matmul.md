# 组装 AllGather + MatMul

[English](../../en/operators/allgather_matmul.md)

[CATCCOS API 列表](../api/README.md) · [编译与运行](../../../examples/allgather_matmul/README.md)

每张卡提供 A 的 `M` 行和本卡 B。[本卡优先的 Kernel](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp) 在聚集其他卡的输入时，先计算本卡的矩阵乘。每张卡输出 `[RankSize × M, N]`，来源卡 `i` 的结果占第 `[i × M, (i + 1) × M)` 行。

## 准备 Host 输入

[`AllGatherMatmulOperator`](../../../examples/allgather_matmul/allgather_matmul_host.h#L39) 公开继承 [`CatccosOperator`](../../../utils/catccos_operator.h#L35)，重写下列五个方法，沿用基类的 `GetSymmetricSize` 查询通信区大小。

| 虚函数 | 功能 |
| --- | --- |
| `CheckCocTilingParams` | 检查分块参数。 |
| `AllocateDeviceSpace` | 分配设备内存并加载输入。 |
| `WriteResultFile` | 将结果从设备拷回 Host 并保存。 |
| `GetWorkspaceSize` | 查询工作区及填充所需字节数。 |
| `GetActualKernelType` | 返回 `CocCommType` 枚举值。 |

### 注册算子

```cpp
// 在 allgather_matmul_host.h 中注册 Host 实现。
REGISTER_OPERATOR("AllGatherMatmul", AllGatherMatmulOperator);

// 按注册名创建算子。
auto op = OperatorRegistry::Instance().CreateOperator("AllGatherMatmul");
```

`REGISTER_OPERATOR` 在静态初始化时向 `OperatorRegistry` 注册算子名和对应的工厂函数。

[`CocTilingParams` 和 `KernelParams`](../../../utils/info.h) 保存分块配置与设备指针。Host 在启动 Kernel 前分配输入和输出缓冲区。

## 选择模板参数

[Device 配置](../../../examples/allgather_matmul/allgather_matmul_device.h#L41) 组合 CATLASS 矩阵乘、计算和通信调度器以及 CATCCOS 通信块。片段沿用该头文件中的命名空间和常量。

```cpp
template <
    class ElementA, class LayoutA, class ElementB, class LayoutB, class ElementC, class LayoutC, bool EnablePadding_,
    uint32_t M0_ = 128, uint32_t N0_ = 256, uint32_t K0_ = 256>
struct AllGatherMatmulConfig {
    // 配置矩阵乘和 B 的可选填充。
    using ArchTag = Catlass::Arch::AtlasA2;

    static constexpr bool ENABLE_UNIT_FLAG = true;
    using MmadDispatchPolicy = Catlass::Gemm::MmadAtlasA2Pingpong<ENABLE_UNIT_FLAG>;

    using L1TileShape = Catlass::GemmShape<M0_, N0_, K0_>;
    using L0TileShape = Catlass::GemmShape<M0_, N0_, 64>;

    using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
    using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
    using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;

    static constexpr bool IS_DYNAMIC = true;

    using PaddingHelperB = typename Catccos::Padding::PaddingHelper<BType, EnablePadding_>;
    using LayoutWB = typename PaddingHelperB::LayoutW;
    using ActualTypeB = typename PaddingHelperB::ActualType;
    using GlobalPaddingB = typename PaddingHelperB::GlobalPadding;

    using BlockMmad =
        Catlass::Gemm::Block::BlockMmad<MmadDispatchPolicy, L1TileShape, L0TileShape, AType, ActualTypeB, CType>;

    // 为计算和通信分别分配矩阵块。
    using BlockMmadScheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;
    using BlockCommScheduler = Catccos::Comm::Block::BlockCommSwizzle<IS_DYNAMIC, void, 0>;

    // 通过 MTE Put 把本卡 A 按行写到对端。
    using RemoteSrcType = AType;
    using RemoteDstType = AType;
    using CopyDirect = Catccos::detail::CopyDirect;
    using CopyTransport = Catccos::detail::CopyTransport;
    using TileRemoteCopy = Comm::Tile::TileRemoteCopy<
        ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void, CopyDirect::Put, CopyTransport::Mte>;
    using TileScheduler = Catlass::Epilogue::Tile::EpilogueIdentityTileSwizzle;

    using CommDispatchPolicy = Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;
    using BlockComm =
        Comm::Block::CommBlock<CommDispatchPolicy, RemoteSrcType, RemoteDstType, void, TileRemoteCopy, TileScheduler>;

    // 将计算和通信组合到同一个 Kernel 中。
    using Kernel = DGemm::Kernel::AllGatherMatmul<
        GlobalPaddingB, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

    using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>;
};
```

`CopyDirect` 指定 `Put` 或 `Get`。[`CopyTransport`](../../../include/catccos/detail/remote_copy_type.hpp#L18) 定义 `Mte`、`Udma` 和 `Rdma`。本例使用 [MTE Put 特化](../../../include/catccos/comm/tile/tile_remote_copy.hpp#L140)。切换搬运方式前，先核对硬件支持情况和[通信策略](../api/comm/comm_dispatch_policy.md)。

## 传入运行参数

[`RunAgmmDeviceOp`](../../../examples/allgather_matmul/allgather_matmul_wrapper.cpp#L52) 使用上述配置选出的 `DeviceOp`。实参顺序与本卡优先版 Kernel 的 `Arguments` 一致。

```cpp
// 传入形状、卡号、卡数、数据指针和通信区。
typename DeviceOp::Arguments args{
    problemShape, static_cast<uint32_t>(rankId), static_cast<uint32_t>(rankSize),
    cocTiling.commInterval, aPtr, bPtr, cPtr, workspaceDevice, gmSymmetric,
    commCoreSplit, commBlockShape, commTileShape};

// 转换参数，在调用方指定的流上启动 Kernel。
DeviceOp deviceOp;
deviceOp.Initialize(args);
deviceOp.Run(stream, blockDim, fftsAddr);
```

[`DeviceDGemm`](../../../include/catccos/dgemm/device/device_dgemm.hpp) 从 Kernel 类型取得 `Arguments` 和 `Params`。`Initialize` 将实参转换为设备参数。`Run` 提交 Kernel，并在内部同步等待流执行完成，此后 Host 可读取输出。`fftsAddr` 为核间同步使用的基址。
