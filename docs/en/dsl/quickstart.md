# TLA Dist DSL quick start

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [简体中文](../../zh/dsl/quickstart.md)

Run Matmul-ReduceScatter on two Ascend 950PR or 950DT devices. Each rank computes a local matrix product. The example sums the products and distributes equal row slices to the two ranks. Check IR generation first, then verify the device output.

| Environment | Where to start |
| --- | --- |
| New checkout | [Build the DSL and SHMEM from source](build.md), then return here. |
| DSL installed, no devices available | Run step 1 only. It does not initialize SHMEM. |
| Two devices available | Run steps 1 and 2 and check both ranks. |

## 1. Generate frontend IR

Start at the CATCCOS repository root. Run all subsequent commands from `python/tla_dist_dsl`.

```bash
cd python/tla_dist_dsl
python examples/fusion_ops/matmul_reduce_scatter.py --dump-tlair
```

The command prints frontend MLIR. This checks Python imports and IR construction without running a device kernel.

## 2. Verify two-device output

Use two devices with P2P DMA_ADD support. Keep the device visibility assigned by your scheduler. Check that the active environment can import compatible PyTorch, `torch_npu` and SHMEM packages.

```bash
python -c "import torch, torch_npu, shmem"
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/matmul_reduce_scatter.py --force-recompile
```

**Success criteria** are a zero exit code and `passed=True` on both rank 0 and rank 1. `max_abs_error` is the maximum absolute difference from the local CPU reference. `kernel.o` identifies the compiled binary.

With the defaults `M=2060`, `N=2516` and `K=166`, each rank receives a `1030 × 2516` FP32 result. For custom shapes, M must be divisible by the rank count. Both inputs must use FP16 or both must use BF16. Run `python examples/fusion_ops/matmul_reduce_scatter.py --help` for details.

## Next steps

- [Read the Matmul-ReduceScatter implementation](../../../python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py) to see how computation overlaps with reduction.
- [Run QuantMatmul-AllToAll](quant_matmul_alltoall.md) to verify single-node and two-node transfers and measure effective bandwidth.
- [Look up communication APIs](api.md) to choose copy and synchronization operations.
