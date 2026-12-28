<h1 align="center">CATCCOS</h1>

<p align="center">
  <a href="README.md"><strong>中文</strong></a> |
  <a href="README_en.md"><strong>English</strong></a>
</p>

<p align="center">
  <a href="docs/README_en.md"><strong>Documentation</strong></a> |
  <a href="docs/en/operators.md"><strong>Operators</strong></a> |
  <a href="docs/en/api/README.md"><strong>C++ API</strong></a> |
  <a href="docs/en/FAQ.md"><strong>FAQ</strong></a>
</p>

## 📌 Introduction

CATCCOS (**CA**NN **T**emplates for **C**ompute-**C**ommunication **O**verlap **S**ubroutines) is a library for overlapping computation and communication across Ascend NPUs. In [AllGather + MatMul](examples/allgather_matmul/README_en.md), each NPU starts multiplying its local matrices while receiving data from its peers. As each block arrives, the NPU can process it while the next block is in transit.

**C++ templates** follow the [CATLASS](https://gitcode.com/cann/catlass) [layered design](docs/en/design/README.md). The [Device layer](docs/en/api/dgemm/device/device_dgemm.md) launches the operator from the host. The Kernel schedules rounds of computation and communication. The Block layer assigns matrix blocks and transfers to cores. The Tile layer performs the operations within each block. You can reuse the matrix multiplication templates and change the [scheduling strategy](docs/en/design/swizzle.md) or [transport](docs/en/design/transport.md).

<p align="center">
  <img src="docs/images/allgather_matmul_layers_en.svg" alt="AllGather + MatMul templates for matrix multiplication on AIC and data transfer on AIV" width="100%">
</p>

## ⚡️ Quick Start

Start with **MatMul + ReduceScatter** on two NPUs. Each NPU computes a local matrix product. The two NPUs add the products element by element and split the sum by row. Rank 0 keeps the top half and rank 1 keeps the bottom half.

- [Run the example](docs/en/quickstart.md) — Choose [Atlas A2/A3](examples/matmul_reduce_scatter/README_en.md) or [Ascend 950](examples/ascend950_matmul_reduce_scatter/README_en.md). Run `build.sh` and `run.sh` and check for `PASS` on each test case.
- [Develop an operator](docs/en/operators/implementation_patterns.md) — Assemble compute and communication templates and schedule work across cores.
- [Double buffering](docs/en/design/pipeline.md) — Use the two-rank examples to trace the input and output regions of each round and see when buffers can be reused.

## 📁 Directory Structure

```text
catccos
├── 3rdparty                # CATLASS and SHMEM submodules
├── docs                    # Guides, design notes, and API references
├── examples                # C++ examples, build scripts, and result checks
├── include/catccos         # C++ template headers
│   ├── comm                # Communication scheduling, transfers, and synchronization
│   ├── dgemm               # Distributed matrix multiplication and fused kernels
│   └── epilogue            # Quantization, dequantization, and activation
├── pre-commit              # Code checks and formatting rules
├── tests                   # C++ unit tests and dynamic tiling tests
├── tools                   # AscendTimer utilities
└── utils                   # Operator registration, logging, and memory management
```

## 💻 Hardware and Software Requirements

Use a [CANN-compatible Linux distribution](https://www.hiascend.com/hardware/compatibility) on `aarch64` or `x86_64`. Install the drivers, firmware, and [CANN toolkit](https://www.hiascend.com/en/cann/download) for your device.

| Ascend products | CANN for C++ templates |
| --- | --- |
| Atlas A2 / A3 | 8.5.0 or later |
| Ascend 950PR&950DT series products | 9.0.0 or later, 9.1.0 or later for SHMEM UDMA |

These requirements follow the pinned [CATLASS](https://gitcode.com/cann/catlass/blob/3c6444de040dfbbf0c46a60b2aefd64dd4530ad6/README_en.md) and [SHMEM](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/docs/quickstart_en.md) versions. SHMEM UDMA on Ascend 950 also requires HDK 25.5.6 or later. SIMT UDMA requires CANN 9.2.0 or later. SHMEM UDMA (CANN 9.1.0+ and HDK 25.5.6+) is used by C++ examples that initiate UDMA transfers through SHMEM. Running PyTorch extensions or generating and checking ACLNN reference results with `torch_npu` also requires the `cann-ops` package for the target hardware. See the [operator list](docs/en/operators.md) for supported devices, transports, and data types.

| Dependency | Version |
| --- | --- |
| GCC | 7.5 ≤ GCC < 13 |
| CMake | 3.20 or later |
| Python | 3.10–3.12 for generating test data and checking results. See [requirements.txt](requirements.txt). |

[Build and runtime FAQ](docs/en/FAQ.md) · [Pre-commit checks](docs/en/pre-commit-guide.md)
