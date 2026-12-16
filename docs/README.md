# CATCCOS 文档

[English](README_en.md)

## 从哪里开始

| 开发任务 | C++ 模板 | Python DSL |
| --- | --- | --- |
| 运行第一个算子 | [快速上手](zh/quickstart.md) | [构建并验证 Matmul-ReduceScatter](zh/dsl/quickstart.md) |
| 查找样例 | [算子与硬件支持](zh/operators.md) | [融合算子样例](../python/tla_dist_dsl/README.md) |
| 编写 kernel | [分层 API](zh/api/api.md) | [通信 API 速查](zh/dsl/api.md) |
| 设计计算和通信流水 | [实现模式](zh/operators/implementation_patterns.md) · [CommSwizzle 调度](zh/comm_swizzle/comm_swizzle_algorithm.md) | [QuantMatmul-AllToAll 分轮通信与带宽测试](zh/dsl/quant_matmul_alltoall.md) |

提交代码前请阅读 [Pre-commit 指南](zh/pre-commit-guide.md)。下文介绍 C++ 模板的层级和源码目录。

## 模板分层架构

CATCCOS 沿 CATLASS 风格分为四层，自顶向下组合：

| 层级 | 命名空间 / 路径 | 职责 |
|------|----------------|------|
| **Kernel** | `Catccos::DGemm::Kernel::*`、`Catccos::Comm::Kernel::*` | 完整融合算子，编排计算与通信流水线 |
| **Block** | `Catccos::DGemm::Block::*`、`Catccos::Comm::Block::*` | 单核 MMAD 或通信块逻辑及调度 |
| **Tile** | `Catccos::Comm::Tile::*` | 远端数据搬运（Put/Get，MTE/UDMA/RDMA） |
| **Basic** | `AscendC::*`、ACLSHMEM | 硬件指令与对称内存原语 |

头文件目录：

```text
include/catccos/
├── catccos.hpp           # 核心工具（CommSwizzle、坐标辅助）
├── dgemm/                # 分布式 GEMM 融合
│   ├── kernel/           # 融合 Kernel 模板
│   ├── block/            # 计算调度与 swizzle
│   └── device/           # DeviceDGemm 主机侧启动器
├── comm/                 # 远端内存与集合通信
│   ├── block/
│   ├── tile/
│   └── kernel/           # 纯通信 Kernel
├── epilogue/             # 量化/反量化 epilogue
└── detail/               # CopyDirect、CopyTransport 等枚举
```

分层示意图见项目根目录 [README](../README.md) 中的 `docs/zh/images/api_level.drawio.svg`。

## 硬件平台

| 平台标识 | 说明 |
|---------|------|
| **Atlas A2系列产品、Atlas A3系列产品** | 标注这两个产品系列的算子同时支持Atlas A2系列产品和Atlas A3系列产品 |
| **Ascend 950PR&950DT系列产品** | 标注为“Ascend 950PR&950DT系列产品”的算子仅支持该产品系列，示例目录前缀为 `ascend950_*` |

算子与平台的对应关系见 [算子总览](zh/operators.md)。

## 相关目录

| 目录 | 说明 |
|------|------|
| [examples/](../examples/CMakeLists.txt) | C++ 样例和 PyTorch 绑定的构建入口 |
| [python/tla_dist_dsl/](../python/tla_dist_dsl/README.md) | Python DSL、编译器和多卡样例 |
| [include/catccos/](../include/catccos/catccos.hpp) | 模板头文件（header-only 库） |
| [utils/](../utils/info.h) | 共享 Host 代码（算子注册、SHMEM 初始化等） |
| [tools/](../tools/README.md) | AscendTimer 性能采集工具 |
