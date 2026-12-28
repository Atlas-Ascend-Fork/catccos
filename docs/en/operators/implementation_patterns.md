# Host Integration and Kernel Development

[简体中文](../../zh/operators/implementation_patterns.md)

[Documentation Home](../../README_en.md) · [Quick Start](../quickstart.md) · [Operator List](../operators.md)

Consider [AllGather + MatMul](../../../examples/allgather_matmul/README_en.md) on Atlas A2 / A3. Each rank already computes `A [M, K] × B [K, N]`. Adding AllGather requires receiving A from the other ranks and writing the result for source rank i to rows `[i × M, (i + 1) × M)` of C.

## 1 Host Integration

| Reading Order | Interface | Behavior |
| --- | --- | --- |
| [main.cpp](../../../examples/allgather_matmul/main.cpp) | `CocTilingParams` | Sets matrix dimensions, blocks per round, rank ID, and rank count. Each process binds to its device and initializes SHMEM. |
| [Host implementation](../../../examples/allgather_matmul/allgather_matmul_host.h) | `AllGatherMatmulOperator` | Loads A and B from input files, allocates C, and checks whether B's layout requires additional workspace. |
| [Device configuration](../../../examples/allgather_matmul/allgather_matmul_device.h) | `AllGatherMatmulConfig` | Combines compute types, communication policies, and schedulers to select the kernel type. |
| [Launcher](../api/dgemm/device/device_dgemm.md) | `Initialize`, `Run` | Converts host `Arguments` to `Params` and launches the kernel on the specified stream. |

[CatccosOperator](../../../utils/catccos_operator.h) defines interfaces for argument checks, memory allocation, and result writeback. Examples using the [registry](../../../utils/operator_registry.h) create objects by name.

```cpp
// Register in the AllGather MatMul host implementation during program initialization.
REGISTER_OPERATOR("AllGatherMatmul", AllGatherMatmulOperator);

// In main.cpp, create the operator by name before allocating A, B, and output C.
auto op = OperatorRegistry::Instance().CreateOperator("AllGatherMatmul");
```

## 2 Select Blocks and Tiles

You can reuse the existing CATLASS MatMul components. To fuse operations, first decide whether to transfer A or the product, then define the region each round processes.

| Component | Choice in This Example | Responsibility |
| --- | --- | --- |
| `BlockMmad` | CATLASS MatMul block | Sets multiply-accumulate types and L1 and L0 tile sizes. |
| [BlockMmadScheduler](../api/dgemm/block/block_swizzle_allgather.md) | `GemmBlockSwizzleAllGatherMesh` | Selects the source rank and position in C for the current compute block. |
| [BlockCommScheduler](../api/comm/block/comm_block_swizzle.md) | `BlockCommSwizzle` | Selects the peer and rows of A for the current communication core. |
| [BlockComm](../api/comm/block/comm_block_remote_copy.md) | `CommBlock` | Divides a communication block into tiles. |
| [TileRemoteCopy](../api/comm/tile/tile_remote_copy.md) | MTE PUT | Writes a local tile of A to the corresponding slot on the peer. |

```cpp
// These aliases in AllGatherMatmulConfig reuse existing layouts and types.
using BlockMmadScheduler = Catccos::DGemm::Block::GemmBlockSwizzleAllGatherMesh<7, 1>;
using BlockCommScheduler = Catccos::Comm::Block::BlockCommSwizzle<IS_DYNAMIC, void, 0>;
using Kernel = Catccos::DGemm::Kernel::AllGatherMatmul<
    GlobalPaddingB, BlockMmad, BlockComm, BlockMmadScheduler, BlockCommScheduler, WORKSPACE_STAGES>;
using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>;
```

## 3 Pass Kernel Arguments

The [AllGather MatMul template parameters](../api/dgemm/kernel/allgather_matmul_with_local_mm_opt.md) select the implementation. At runtime, [CocTilingParams and KernelParams](../../../utils/info.h) hold the partitioning configuration and data pointers. Assemble the arguments in the order of the selected kernel's `Arguments` fields.

| Parameter | Meaning in This Example |
| --- | --- |
| `problemShape` | `[M, N, K]`. The example CSV uses `M,K,N` column order. |
| `rankIdx`, `rankSize` | Local rank ID and total participating ranks. |
| `commInterval` | L1 blocks along M per round. Here this gives `3 × 128 = 384` rows. |
| `ptrA`, `ptrB`, `ptrC` | Device addresses of local inputs and output. C must hold results from all sources. |
| `ptrWB`, `ptrSymmetric` | Workspace for padding B, allocated as needed, and the cross-rank exchange region, partitioned by slot and source rank. |
| `commCoreSplit` | `[data cores, rank cores]`. |
| `commBlockShape`, `commTileShape` | `[rows, columns]` at block and tile levels. |

Each coordinate component uses `uint32_t`. The unit of `commInterval` varies by kernel. Check the target kernel's shape calculations before porting.

## 4 Run and Verify

```cpp
// From the B padding branch in main.cpp. args already references the data and workspace.
using DeviceOp = ConfigPadding::Device;
DeviceOp deviceOp;
deviceOp.Initialize(args);
deviceOp.Run(stream, blockNum, fftsAddr);
```

This example obtains `blockNum` from `GetCoreNumAic()`. After launch, the host waits for the stream to finish and copies the output back for verification. In the [kernel source](../../../include/catccos/dgemm/kernel/allgather_matmul_with_local_mm_opt.hpp), trace the local MatMul, remote transfers, and receive slot reuse separately.

Test a single round of full blocks, a partial block in the last round, and at least three rounds to exercise reuse of slot 0. Use different inputs on each rank to expose source ordering errors.

## 5 Other Fusion Patterns

| Goal | What to Check | Example |
| --- | --- | --- |
| Reduction after MatMul | When each block enters the sum and which rows the output retains. | [ReduceScatter](../../../examples/matmul_reduce_scatter/README_en.md) · [AllReduce](../../../examples/matmul_allreduce/README_en.md) |
| Low-precision computation | Scale dimensions and physical layouts of A and B. | [MXFP8 AllGather MatMul](../../../examples/ascend950_fp8_mx_allgather_matmul/README_en.md) |
| Hierarchical all-to-all | Column count after splitting N, destination rank, and output row offset. | [QuantMatmul AllToAll](../../../examples/ascend950_quant_matmul_alltoall/README_en.md) |
| Variable-length expert communication | Token counts and prefix sums for every expert, including experts with zero tokens. | [AllToAllV Grouped MatMul](../../../examples/ascend950_alltoallv_grouped_matmul/README_en.md) |
| Expert routing and combination | Routing, expert computation, return transfers, and restoration of the original row order. | [Dispatch FFN Combine](../../../examples/dispatch_ffn_combine/README_en.md) |
| Communication after quantization | Locate data and scales separately. Both must be ready before use. | [MX Quant AllGather](../../../examples/ascend950_mx_quant_allgather/README_en.md) |

Further reading · [Double-buffered Pipeline](../design/pipeline.md) · [Troubleshooting and Analysis](../FAQ.md)
