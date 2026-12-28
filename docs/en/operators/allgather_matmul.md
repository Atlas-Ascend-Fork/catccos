# Assemble AllGather + MatMul

[简体中文](../../zh/operators/allgather_matmul.md)

[CATCCOS API List](../api/README.md) · [Build and run the example](../../../examples/allgather_matmul/README_en.md)

Each rank supplies `M` rows of A and a local B. The [local-first kernel](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp) computes the local contribution while gathering rows from other ranks. Rank `i` contributes rows `[i × M, (i + 1) × M)` of the output. Each rank stores a result of shape `[RankSize × M, N]`.

## Prepare the host inputs

[`AllGatherMatmulOperator`](../../../examples/allgather_matmul/allgather_matmul_host.h#L39) publicly inherits from [`CatccosOperator`](../../../utils/catccos_operator.h#L35). It overrides five methods and inherits the default `GetSymmetricSize` for the communication buffer.

| Virtual function | Description |
|--------|------|
| `CheckCocTilingParams` | Checks the validity of tiling parameters |
| `AllocateDeviceSpace` | Allocates Device memory and loads input data |
| `WriteResultFile` | Transfers the computation result D2H and saves it |
| `GetWorkspaceSize` | Returns the number of workspace / padding bytes |
| `GetActualKernelType` | Returns the `CocCommType` enum value |

### Register the operator

```cpp
// Register the host implementation in allgather_matmul_host.h.
REGISTER_OPERATOR("AllGatherMatmul", AllGatherMatmulOperator);

// Create an instance by its registered name.
auto op = OperatorRegistry::Instance().CreateOperator("AllGatherMatmul");
```

The `REGISTER_OPERATOR` macro registers the operator name and factory function into the `OperatorRegistry` singleton during static initialization.

[`CocTilingParams` and `KernelParams`](../../../utils/info.h) carry the tiling choices and device pointers. The host allocates the input and output buffers before launching the kernel.

## Choose the template parameters

The [device configuration](../../../examples/allgather_matmul/allgather_matmul_device.h#L41) selects a CATLASS matrix multiply, separate compute and communication schedulers, and a CATCCOS communication block. The following excerpt uses the namespaces and constants from that header.

```cpp
template <
    class ElementA, class LayoutA, class ElementB, class LayoutB, class ElementC, class LayoutC, bool EnablePadding_,
    uint32_t M0_ = 128, uint32_t N0_ = 256, uint32_t K0_ = 256>
struct AllGatherMatmulConfig {
    // Configure the matrix multiply and the optional padding of B.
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

    // Assign output blocks and communication blocks independently.
    using BlockMmadScheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;
    using BlockCommScheduler = Catccos::Comm::Block::BlockCommSwizzle<IS_DYNAMIC, void, 0>;

    // Send rows of A to peer ranks with MTE Put.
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

    // Combine the compute and communication paths in one kernel.
    using Kernel = DGemm::Kernel::AllGatherMatmul<
        GlobalPaddingB, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;

    using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>;
};
```

`CopyDirect` selects `Put` or `Get`. [`CopyTransport`](../../../include/catccos/detail/remote_copy_type.hpp#L18) defines `Mte`, `Udma` and `Rdma`. This example uses the [MTE Put specialization](../../../include/catccos/comm/tile/tile_remote_copy.hpp#L140). Check the hardware and [communication policy](../api/comm/comm_dispatch_policy.md) before changing the transfer engine.

## Pass the runtime arguments

[`RunAgmmDeviceOp`](../../../examples/allgather_matmul/allgather_matmul_wrapper.cpp#L52) receives `DeviceOp` from the selected configuration. The argument order follows the local-first kernel's `Arguments` structure.

```cpp
// Supply the shapes, rank information, data pointers and communication buffers.
typename DeviceOp::Arguments args{
    problemShape, static_cast<uint32_t>(rankId), static_cast<uint32_t>(rankSize),
    cocTiling.commInterval, aPtr, bPtr, cPtr, workspaceDevice, gmSymmetric,
    commCoreSplit, commBlockShape, commTileShape};

// Set the cross-core synchronization base and launch on the caller's stream.
uint64_t fftsAddr = shmemx_get_ffts_config();
DeviceOp deviceOp;
deviceOp.Initialize(args);
deviceOp.Run(stream, blockDim, fftsAddr);
```

[`DeviceDGemm`](../../../include/catccos/dgemm/device/device_dgemm.hpp) obtains `Arguments` and `Params` from its kernel template parameter. `Initialize` converts the arguments to device parameters. `Run` submits the kernel and synchronizes the stream internally before returning. `fftsAddr` is the base address used by cross-core synchronization.
