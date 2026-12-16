# CATCCOS Documentation

[简体中文](README.md)

## Start here

| Task | C++ templates | Python DSL |
| --- | --- | --- |
| Run a first example | [Quick start](en/quickstart.md) | [Build and verify Matmul-ReduceScatter](en/dsl/quickstart.md) |
| Find an example | [Operators and hardware support](en/operators.md) | [Fusion examples](../python/tla_dist_dsl/README_en.md) |
| Write a kernel | [Layered APIs](en/api/api.md) | [Communication API quick reference](en/dsl/api.md) |
| Overlap compute and communication | [Implementation patterns](en/operators/implementation_patterns.md) · [CommSwizzle scheduling](en/comm_swizzle/comm_swizzle_algorithm.md) | [QuantMatmul-AllToAll rounds and bandwidth measurement](en/dsl/quant_matmul_alltoall.md) |

Read the [pre-commit guide](en/pre-commit-guide.md) before contributing. The following sections describe the C++ template layers and source directories.

## Layered Template Architecture

CATCCOS is divided into four layers in the CATLASS style, composed top-down:

| Layer | Namespace / Path | Responsibility |
|------|----------------|------|
| **Kernel** | `Catccos::DGemm::Kernel::*`, `Catccos::Comm::Kernel::*` | Complete fusion operators, orchestrating compute and communication pipelines |
| **Block** | `Catccos::DGemm::Block::*`, `Catccos::Comm::Block::*` | Per-core MMAD or communication block logic and scheduling |
| **Tile** | `Catccos::Comm::Tile::*` | Remote data transfer (Put/Get, MTE/UDMA/RDMA) |
| **Basic** | `AscendC::*`, ACLSHMEM | Hardware instructions and symmetric memory primitives |

Header file directory:

```text
include/catccos/
├── catccos.hpp           # Core utilities (CommSwizzle, coordinate helpers)
├── dgemm/                # Distributed GEMM fusion
│   ├── kernel/           # Fusion Kernel templates
│   ├── block/            # Compute scheduling and swizzle
│   └── device/           # DeviceDGemm host-side launcher
├── comm/                 # Remote memory and collective communication
│   ├── block/
│   ├── tile/
│   └── kernel/           # Pure communication Kernels
├── epilogue/             # Quantization/dequantization epilogue
└── detail/               # Enums such as CopyDirect and CopyTransport
```

The layered architecture diagram is in `docs/en/images/api_level.drawio.svg` in the root-directory [README](../README_en.md).

## Hardware Platforms

| Platform | Description |
|---------|------|
| **Atlas A2 products, Atlas A3 products** | Operators labeled with these two product series support both Atlas A2 products and Atlas A3 products |
| **Ascend 950PR&950DT products** | Operators labeled "Ascend 950PR&950DT products" support only this product series, and their sample directories are prefixed with `ascend950_*` |

For the mapping between operators and platforms, see [Operator Overview](en/operators.md).

## Related Directories

| Directory | Description |
|------|------|
| [examples/](../examples/CMakeLists.txt) | Build targets for C++ examples and PyTorch bindings |
| [python/tla_dist_dsl/](../python/tla_dist_dsl/README_en.md) | Python DSL, compiler and multi-device examples |
| [include/catccos/](../include/catccos/catccos.hpp) | Template header files (header-only library) |
| [utils/](../utils/info.h) | Shared host code (operator registration, SHMEM initialization, and so on) |
| [tools/](../tools/README_en.md) | AscendTimer performance profiling tool |
