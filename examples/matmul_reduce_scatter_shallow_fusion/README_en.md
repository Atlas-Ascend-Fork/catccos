# MatMul + ReduceScatter (shallow fusion)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank computes `Aᵢ × Bᵢ`. The ranks sum corresponding elements and split the result evenly into `RankSize` row blocks. Rank `r` keeps block `r`.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 series products | The AIV uses MTE GET to fetch its assigned row blocks from SHMEM on each rank, reduces them and writes the result locally. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. Here `M` follows the run script's convention and counts output rows per rank. The executable and generator receive the global row count `global_M`, where `global_M = RankSize × M`. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[RankSize × M, K]` | FP16 | Local left matrix in row-major order. |
| `B` | Input | `[K, N]` | FP16 | The logical shape stays the same. `transB` controls the storage order. |
| `C` | Output | `[M, N]` | FP16 | Rank `r` keeps M rows starting at zero-based row `r × M` in the global result. |

## Constraints

- The scripts run on a single host. CSV regression tests support 2, 4, 8 or 16 NPUs. Individual cases support 2 to 16 NPUs. Devices must be able to access one another through SHMEM. List distinct device IDs in ascending order.
- M, N and K must be positive integers in the `uint32_t` range. A always uses row-major storage. Store B as `[K, N]` for `transB = 0` (default) or `[N, K]` for `transB = 1`.
- For both layouts, the script generates the ACLNN reference from untransposed inputs first, which requires `K, N ≤ 65535`. The limits below apply to the 1 GiB SHMEM data region on each NPU. Inputs, outputs, synchronization flags, workspace and reference data require additional memory.
- The 64 KiB communication buffer must hold one row of FP16 output, so `N ≤ 32768`. Shared data must satisfy `2 × RankSize × M × N < 1073741824` bytes. For direct executable launches, the global row count must be divisible by `RankSize`.

## Build, run and verify

### Build and run one case

Run the commands from the repository root in Bash. Follow the [repository README](../../README_en.md) to prepare a CANN toolkit, PyTorch and `torch_npu` environment for the target hardware. If a compatible SHMEM installation is available, source its `install/set_env.sh` first.

```bash
source "${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"
source examples/utils/setup.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import torch, torch_npu, numpy, scipy'
bash examples/matmul_reduce_scatter_shallow_fusion/scripts/build.sh /tmp/catccos-build
run_root=$(mktemp -d /tmp/matmul_reduce_scatter_shallow_fusion.XXXXXX)
CATCCOS_SEED=2026 bash examples/matmul_reduce_scatter_shallow_fusion/scripts/run.sh 0,2 3 257 255 \
    /tmp/catccos-build/bin "$run_root/case"
```

The target is `dav-c220`. Start with an empty build directory and use a new directory after changing the source, CANN, SHMEM or hardware. Keep the entire `bin/` directory, including `libmatmul_reduce_scatter_shallow_fusion_impl.so`.

### Run a CSV batch

```bash
bash examples/matmul_reduce_scatter_shallow_fusion/scripts/run.sh 0,2 /tmp/catccos-build/bin
```

The columns in [scripts/test_shapes.csv](scripts/test_shapes.csv) are `M,K,N,transB,seed`. Each row supplies the seed for its data. Custom cases take `M N K` in that order and use random data by default. Set `CATCCOS_SEED=2026` to reproduce a case in the same environment.

```text
run.sh device_id_list [bin_dir [new_output_dir]]
run.sh device_id_list M N K bin_dir new_output_dir [transB]
matmul_reduce_scatter_shallow_fusion rank_size rank_id ip_port global_M N K data_path [device_id_list [transB]]
```

`bin_dir` defaults to `/tmp/catccos-build/bin`. If you specify `new_output_dir`, it must not exist yet. Omit it for a temporary directory in batch mode. The script sets `ASCEND_RT_VISIBLE_DEVICES` and passes local IDs `0,1,…` to the program. For direct launches, start one process per rank. `global_M` is the global input row count and must be divisible by `RankSize`. Use the same layout, shape and communication parameters on every rank.

`CATCCOS_PORT` defaults to 18871 and `CATCCOS_TIMEOUT` to 120 seconds per rank, excluding generation and verification time. Concurrent jobs need separate ports, output directories and idle devices.

### Verify the results

The inputs are `rank_<id>_a.bin` and `rank_<id>_b.bin`. Each rank writes to a shared `output.bin` at its row offset.

The script runs `gen_double_golden_data_mmrs.py mmrs` to generate CPU FP32 and ACLNN FP16 references and `verify_result.py --golden_low` to compare results. In batch mode, each row gets a `case-<number>/` directory. The `output/` subdirectory holds the data. The files `gen-data.log`, `rank-<id>.log` and `verify.log` record generation, execution and verification, respectively. All checks should report `PASS`. Any failure returns a nonzero exit code.

## Related documentation

[`matmul_reduce_scatter_shallow_fusion.hpp` template](../../docs/en/api/dgemm/kernel/matmul_reduce_scatter_shallow_fusion.md) · [Operator overview](../../docs/en/operators.md)
