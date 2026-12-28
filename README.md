<h1 align="center">CATCCOS</h1>

<p align="center">
  <a href="README.md"><strong>中文</strong></a> |
  <a href="README_en.md"><strong>English</strong></a>
</p>

<p align="center">
  <a href="docs/README.md"><strong>项目文档</strong></a> |
  <a href="docs/zh/operators.md"><strong>算子清单</strong></a> |
  <a href="docs/zh/api/README.md"><strong>C++ API</strong></a> |
  <a href="docs/zh/FAQ.md"><strong>常见问题</strong></a>
</p>

## 📌 简介

CATCCOS（**CA**NN **T**emplates for **C**ompute-**C**ommunication **O**verlap **S**ubroutines）是面向昇腾多卡场景的通算融合算子模板库。以 [AllGather + MatMul](examples/allgather_matmul/README.md) 为例，每张卡先用本卡数据做矩阵乘，同时接收其他卡的数据。随后，当前批次的计算可与下一批数据的接收并行执行。

**C++ 模板** 沿用 [CATLASS](https://gitcode.com/cann/catlass) 的[分层设计](docs/zh/design/README.md)。[Device 层](docs/zh/api/dgemm/device/device_dgemm.md)在 Host 侧启动算子，Kernel 层编排多轮计算与通信，Block 层为各核分配矩阵块和通信任务，Tile 层执行块内计算与数据搬运。开发者可以复用矩阵乘模板，按需替换[分块调度](docs/zh/design/swizzle.md)和[通信方式](docs/zh/design/transport.md)。

<p align="center">
  <img src="docs/images/allgather_matmul_layers.svg" alt="AllGather + MatMul 的 C++ 模板分层，AIC 计算矩阵乘，AIV 搬运输入" width="100%">
</p>

## ⚡️ 快速上手

建议从双卡 **MatMul + ReduceScatter** 开始。两张卡分别计算矩阵乘，将结果逐元素相加，再沿行均分。卡 0 保留上半部分，卡 1 保留下半部分。

- [快速开始](docs/zh/quickstart.md)　按机型选择样例，执行 `build.sh` 和 `run.sh`，确认每组用例均打印 `PASS`。
- [算子开发](docs/zh/operators/implementation_patterns.md)　以 AllGather + MatMul 为例，学习如何在 Host 侧组装模板、传入参数并启动 Kernel。
- [双缓冲流水](docs/zh/design/pipeline.md)　对照双卡示意图，查看每轮计算和通信读写的矩阵区域，以及缓冲区的复用时机。

## 📁 目录结构说明

```text
catccos
├── 3rdparty                # CATLASS、SHMEM 子模块
├── docs                    # 开发指南、设计说明、API 参考和常见问题
├── examples                # C++ 算子样例、编译运行脚本和精度校验
├── include/catccos         # C++ 模板头文件
│   ├── comm                # 通信调度、跨卡搬运与同步
│   ├── dgemm               # 分布式矩阵乘与通算融合 Kernel
│   └── epilogue            # 量化、反量化和激活等后处理
├── pre-commit              # 代码检查与格式化配置
├── tests                   # C++ 单元测试与动态 Tiling 测试
├── tools                   # AscendTimer 计时工具
└── utils                   # 算子注册、日志与内存管理
```

## 💻 软硬件配套说明

支持 `aarch64` 和 `x86_64` 架构下的 [CANN 兼容 Linux 系统](https://www.hiascend.com/hardware/compatibility)。请按产品型号安装配套的驱动、固件和 [CANN toolkit](https://www.hiascend.com/zh/cann/download)。

| 昇腾产品 | C++ 所需 CANN 版本 |
| --- | --- |
| Atlas A2 / A3 系列 | 8.5.0 及以上 |
| Ascend 950PR&950DT 系列产品 | 9.0.0 及以上（SHMEM UDMA 需 9.1.0 及以上） |

上表依据仓库配套的 [CATLASS](https://gitcode.com/cann/catlass/blob/3c6444de040dfbbf0c46a60b2aefd64dd4530ad6/README.md) 和 [SHMEM](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/docs/quickstart.md) 整理。使用 SHMEM UDMA 时还需 HDK 25.5.6 及以上版本。SIMT UDMA 要求 CANN 9.2.0 及以上版本。 SHMEM UDMA（CANN 9.1.0+、HDK 25.5.6+）用于基于 SHMEM 接口发起 UDMA 搬运的 C++ 样例。使用 `torch_npu` 生成或校验 ACLNN 参考结果、运行 PyTorch 扩展时，还需安装对应硬件平台的 `cann-ops` 软件包。各样例支持的硬件、通信方式与数据类型见[算子清单](docs/zh/operators.md)。

| 依赖 | 版本要求 |
| --- | --- |
| GCC | 7.5 ≤ GCC < 13 |
| CMake | 3.20 及以上 |
| Python | 3.10–3.12，用于生成测试数据和校验结果。依赖见 [requirements.txt](requirements.txt)。 |

[编译与运行常见问题](docs/zh/FAQ.md) · [提交前检查](docs/zh/pre-commit-guide.md)
