# CATCCOS DGemm Components

For Python communication operations, see the [TLA Dist DSL API reference](../dsl/api.md).

The layered structure of CATCCOS is as follows (taking AllGather Matmul as an example). These components are specialized for data types, data layouts, and math instructions.

| API layer           | API class and/or function names        |
| ---                  | ---                                               |
| Kernel               | `Catccos::DGemm::Kernel::AllGatherMatmul`            |
| Block           | `Catlass::Gemm::Block::BlockMmad` <br /> `Catccos::Comm::Block::CommBlock` <br /> `Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh` <br /> `Catccos::Comm::Block::BlockCommSwizzle` <br /> |
| Tile | `TileRemoteCopy` <br /> |
| Basic                 | `AscendC::DataCopy` |

In CATCCOS, each operator defines two modules: Host and Device. The Host module is mainly responsible for **input/output processing of operator execution**, including Device address space allocation, input data construction, and output result saving. The Device module collects the input parameters of the operator and then **calls the Kernel-layer APIs to execute the operator**.

See [examples/allgather_matmul](../../../examples/allgather_matmul/README_en.md) in the CATCCOS samples, as excerpted below.

```c++
// examples/allgather_matmul/allgather_matmul_host.h
class AllGatherMatmulOperator : public CatccosOperator {
public:
    // Allocates Device memory according to cocTiling; reads inputs when dataFile is not empty, and uses all-1 inputs otherwise.
    void AllocateDeviceSpace(
        KernelParams& params, const CocTilingParams& cocTiling, uint32_t rankId, std::string dataFile) override;

    // Copies Device results to the Host and saves them for result verification.
    void WriteResultFile(
        const KernelParams& params, const CocTilingParams& cocTiling, uint32_t rankId, std::string dataFile) override;
};
```

Device API invocation

The sample assembles the compute and communication components in `AllGatherMatmulConfig` in `examples/allgather_matmul/allgather_matmul_device.h`. The following snippet is a structural illustration. For the complete type definitions and padding configuration, refer to that header file.

```c++
// Step 1: Create the block-layer mmad
// Parameters
using MmadDispatchPolicy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
using L1TileShape = Catlass::GemmShape<M0, N0, K0>;
using L0TileShape = Catlass::GemmShape<M0, N0, 64>;

using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;
using PaddingHelperB = typename Catccos::Padding::PaddingHelper<BType, EnablePadding_>;
using ActualTypeB = typename PaddingHelperB::ActualType;
using GlobalPaddingB = typename PaddingHelperB::GlobalPadding;
using BlockMmad = Catlass::Gemm::Block::BlockMmad<
    MmadDispatchPolicy, L1TileShape, L0TileShape, AType, ActualTypeB, CType
>;

// Step 2: Specify the data swizzle mode during computation
using BlockMmadScheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;

// Step 3: Create the block-layer AllGather
// Parameters
using RemoteSrcType = AType;
using RemoteDstType = AType;
using CopyDirect = Catccos::detail::CopyDirect;
// Specify the direction and mode of data transfer
using CopyTransport = Catccos::detail::CopyTransport;
using TileRemoteCopy = Comm::Tile::TileRemoteCopy<ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void, CopyDirect::Put, CopyTransport::Mte>;
using TileScheduler = Catlass::Epilogue::Tile::EpilogueIdentityTileSwizzle;

using CommDispatchPolicy = Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;
using BlockComm = Comm::Block::CommBlock<
    CommDispatchPolicy,
    RemoteSrcType, RemoteDstType,
    void,
    TileRemoteCopy, TileScheduler
>;

// Step 4: Specify the data transfer policy during communication
using BlockCommScheduler = Catccos::Comm::Block::BlockCommSwizzle<IS_DYNAMIC, void, 0>;

// Step 5: Combine mmad and AllGather at the kernel layer
using AllGatherMatmulKernel = DGemm::Kernel::AllGatherMatmul<
    GlobalPaddingB,
    BlockMmad,
    BlockComm,
    BlockMmadScheduler,
    BlockCommScheduler,
    WORKSPACE_STAGES
>;

// Step 6: Launch the configured Kernel through DeviceDGemm.
using DeviceOp = Catccos::DGemm::Device::DeviceDGemm<AllGatherMatmulKernel>;
```

For the construction of `DeviceOp::Arguments` and the `Initialize` and `Run` calls, refer to `RunAgmmDeviceOp` in [allgather_matmul_wrapper.cpp](../../../examples/allgather_matmul/allgather_matmul_wrapper.cpp).


## Kernel API

The Kernel-layer APIs are the entry point for device-side invocation and the composition point for fusing consecutive matrix multiplications, communication data transfer, or other operations. The code path is under `include/catccos/dgemm/kernel`. The following shows the declaration in `allgather_matmul.hpp`; the preceding sample uses the variant with the `GlobalPaddingB` parameter in `allgather_matmul_with_local_mm_opt.hpp`.

```cpp
namespace Catccos::DGemm::Kernel {
template <
    class BlockMmad_,
    class BlockComm_,
    class BlockMmadScheduler_,
    class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_
>
class AllGatherMatmul;
} // namespace Catccos::DGemm::Kernel
```

## Block API

The Block APIs consist of two parts: "matrix multiply-accumulate" and "communication operator data transfer". Matrix computation uses the BlockMmad interface provided by catlass, and the block-level matrix block computation policy is defined under include/catccos/dgemm/block. The data transfer interfaces and transfer policies of communication operators are implemented under include/catccos/comm/block, supporting remote read/write and local read/write operations.

### Communication Data Transfer

```c++
// include/catccos/comm/block/comm_block_remote_copy.hpp
template <
    class ArchTag_,
    uint32_t UB_STAGES_,
    bool IsDynamic_,
    class SrcType_,
    class DstType_,
    class BlockShape_,
    class TileRemoteCopy_,
    class TileSwizzle_
>
class CommBlock <
    AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, IsDynamic_>,
    SrcType_,
    DstType_,
    BlockShape_,
    TileRemoteCopy_,
    TileSwizzle_
>;
```

## Tile API

Tile-granularity data transfer is implemented under include/catccos/comm/tile, supporting two data transfer directions, put and get (set by CopyDirect), and two data transfer modes, mte and rdma (set by CopyTransport).

```cpp
template <
    class ArchTag,
    bool IsDynamic_, // Whether the tileshape parameters are dynamic
    class SrcType_,
    class DstType_,
    class TileShape_,
    detail::CopyDirect CopyDirect_,
    detail::CopyTransport CopyTransport_
>
struct TileRemoteCopy;
```

## Basic API

Basic-layer APIs encapsulate the actual hardware instruction calls. These instructions accelerate MMAD or data copy operations, abstract hardware capabilities, unlock chip capabilities, and ensure completeness and compatibility. ISASI APIs do not guarantee compatibility across hardware versions.

## Host API

The Host side is responsible for operator I/O and parameter validation, and is decoupled from the Device side through the `CatccosOperator` base class and the operator registration mechanism.

### CatccosOperator

Defined in `utils/catccos_operator.h`. Each operator inherits from it in `*_host.h` and implements the following virtual functions:

| Virtual function | Description |
|--------|------|
| `CheckCocTilingParams` | Checks the validity of tiling parameters |
| `AllocateDeviceSpace` | Allocates Device memory and loads input data |
| `WriteResultFile` | Transfers the computation result D2H and saves it |
| `GetWorkspaceSize` | Returns the number of workspace / padding bytes |
| `GetActualKernelType` | Returns the `CocCommType` enum value |

### Operator Registration

```cpp
// utils/operator_registry.h
REGISTER_OPERATOR("AllGatherMatmul", AllGatherMatmulOperator);

// Used in main.cpp
auto op = OperatorRegistry::Instance().CreateOperator("AllGatherMatmul");
```

The `REGISTER_OPERATOR` macro registers the operator name and factory function into the `OperatorRegistry` singleton during static initialization.

### Common Parameter Structures

- `CocTilingParams` (`utils/info.h`): problem size (m/k/n), tile sizes (m0/k0/n0), and communication tiling parameters
- `KernelParams` (`utils/info.h`): Device-side pointers (ptrA/ptrB/ptrC) and the custom pointer array

## Device API

The Device side launches the Kernel through the `DeviceDGemm` template class, defined in `include/catccos/dgemm/device/device_dgemm.hpp`.

```cpp
namespace Catccos::DGemm::Device {
template <class DGemmKernel>
class DeviceDGemm {
public:
    using Arguments = typename DGemmKernel::Arguments;
    using Params = typename DGemmKernel::Params;

    static size_t GetWorkspaceSize(Arguments const &args);
    Catlass::Status Initialize(Arguments const &args, uint8_t *workspace = nullptr);
    Catlass::Status Run(aclrtStream stream, uint32_t blockDim, uint64_t fftsAddr);
};
}
```

Typical invocation flow: `GetWorkspaceSize` → `Initialize` → `Run`. The kernel entry point is called directly through `<<<>>>` by `KernelAdapter` (`kernel_adapter.hpp`).

## Comm API Index

Communication-related enums are defined in `include/catccos/detail/remote_copy_type.hpp`:

| Enum | Values | Description |
|------|------|------|
| `CopyDirect` | `Put`, `Get` | Data transfer direction: actively write to the remote / read from the remote |
| `CopyTransport` | `Mte`, `Rdma` | Transfer channel: MTE local engine / RDMA remote direct write |

`TileRemoteCopy` specifies `CopyDirect` and `CopyTransport` through template parameters; `CommBlock` encapsulates block-level communication logic. For details, see the Tile API and Block API sections above.

Communication block implementations are located in `include/catccos/comm/block/`, and tile implementations are located in `include/catccos/comm/tile/`.

## Kernel Directory Index

For the complete operator semantics and classification, see [operators.md](../operators.md). The following lists the kernel header files.

### DGemm Kernels (`include/catccos/dgemm/kernel/`)

| Header file | Fusion pattern |
|--------|---------|
| `allgather_matmul.hpp` | AllGather + MatMul |
| `allgather_matmul_with_local_mm_opt.hpp` | AllGather + MatMul (local MM optimization) |
| `allgather_matmul_with_gather_result.hpp` | AllGather + MatMul (outputs the Gather result) |
| `allgather_matmul_with_gather_result_and_local_mm.hpp` | The preceding + local MM optimization |
| `allgather_matmul_with_remote_read.hpp` | AllGather + MatMul (Remote Read) |
| `allgather_matmul_with_remote_read_local_mm_opt.hpp` | Remote Read + local MM optimization |
| `allgather_matmul_with_rdma_write.hpp` | AllGather + MatMul (RDMA Write) |
| `allgather_matmul_dequant.hpp` | AllGather + MatMul + Dequant |
| `allgather_matmul_dequant_bias.hpp` | AllGather + MatMul + Dequant + Bias |
| `matmul_allreduce.hpp` | MatMul + AllReduce |
| `matmul_reduce_scatter.hpp` | MatMul + ReduceScatter |
| `matmul_reduce_scatter_tla.hpp` | MatMul + ReduceScatter (TLA) |
| `matmul_reduce_scatter_mx_tla.hpp` | MX-FP8 MatMul + ReduceScatter |
| `matmul_dequant_reduce_scatter_v2.hpp` | Dequant + MatMul + ReduceScatter |
| `grouped_matmul_alltoallv.hpp` | GroupedMatMul + AllToAllV |
| `grouped_matmul_alltoallv_tla.hpp` | GroupedMatMul + AllToAllV (TLA) |
| `grouped_matmul_alltoallv_mx.hpp` | MX GroupedMatMul + AllToAllV |
| `alltoallv_grouped_matmul.hpp` | AllToAllV + GroupedMatMul |
| `alltoallv_gmm_v2.hpp` | AllToAllV + GMM v2 |
| `alltoallv_gmm_dequant_v2.hpp` | AllToAllV + Dequant GMM v2 |
| `gmm_alltoallv_v2.hpp` | GMM + AllToAllV v2 |
| `ascend950_allgather_matmul.hpp` | AllGather + MatMul for Ascend 950PR&950DT products |
| `ascend950_alltoall_matmul.hpp` | AllToAll + MatMul for Ascend 950PR&950DT products |
| `ascend950_matmul_alltoall.hpp` | MatMul + AllToAll for Ascend 950PR&950DT products |
| `mx_allgather_matmul.hpp` | MX AllGather + MatMul |

### Comm Kernels (`include/catccos/comm/kernel/`)

| Header file | Fusion pattern |
|--------|---------|
| `quant_allgather.hpp` | Quant AllGather (BF16 → HiF8) |
| `quant_alltoall.hpp` | Quant AllToAll (BF16 → HiF8) |
| `mx_quant_allgather.hpp` | MX Quant + AllGather |
