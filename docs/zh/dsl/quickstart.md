# 快速上手 TLA Dist DSL

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [English](../../en/dsl/quickstart.md)

本例在两张 Ascend 950PR 或 950DT 上运行 Matmul-ReduceScatter。每个 rank 计算本地矩阵积，两个 rank 的结果相加后按行均分。先检查前端能否生成 IR，再上卡校验输出。

| 当前环境 | 从哪一步开始 |
| --- | --- |
| 首次使用 CATCCOS | 先按[源码构建指南](build.md)安装 DSL 和 SHMEM，再回到本页。 |
| 已安装 DSL，暂时没有可用设备 | 只执行第 1 步，无需初始化 SHMEM。 |
| 已有可用的双卡环境 | 执行第 1、2 步，检查两个 rank 的结果。 |

## 1. 生成前端 IR

从 CATCCOS 根目录进入样例所在的 Python 工程。后续命令都在 `python/tla_dist_dsl` 下执行。

```bash
cd python/tla_dist_dsl
python examples/fusion_ops/matmul_reduce_scatter.py --dump-tlair
```

命令会打印前端 MLIR。此步检查 Python 导入和 IR 构造，不执行设备 kernel。

## 2. 验证双卡输出

选择两张支持 P2P DMA_ADD 的设备。使用调度器时保留它分配的可见设备。确认当前环境可导入配套的 PyTorch、`torch_npu` 和 SHMEM。

```bash
python -c "import torch, torch_npu, shmem"
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/matmul_reduce_scatter.py --force-recompile
```

**通过条件**为命令正常退出，rank 0 和 rank 1 均打印 `passed=True`。`max_abs_error` 是本卡输出相对 CPU 参考值的最大绝对误差，`kernel.o` 指向编译产物。

默认 `M=2060`、`N=2516`、`K=166`，每张卡得到 `1030 × 2516` 的 FP32 结果。自定义输入时，M 必须能被 rank 数整除，两个输入同为 FP16 或同为 BF16。可用 `python examples/fusion_ops/matmul_reduce_scatter.py --help` 查看参数。

## 下一步

- [阅读 Matmul-ReduceScatter 源码](../../../python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py)，了解计算和归约如何交叠。
- [运行 QuantMatmul-AllToAll](quant_matmul_alltoall.md)，验证单机和双机通信，测量融合算子的有效带宽。
- [查看通信 API](api.md)，选择搬运和同步方式。
