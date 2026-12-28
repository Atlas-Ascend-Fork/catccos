# GroupedMatMul + AllToAllV (small M)

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

Each rank performs grouped matrix multiplication using local expert weights and returns the results to the source ranks according to the token count table. Each source receives M rows in global expert order.

| Supported hardware | Communication |
| --- | --- |
| Atlas A2 series products | The AIV uses MTE PUT to write each group's results to the source rank's SHMEM shard. |

## Sample parameters

`RankSize` is the number of participating NPUs, with one rank per NPU. `E` is the total number of experts and `L = E / RankSize` is the number per rank. The table lists logical shapes per rank.

| Parameter | Direction | Shape | Type | Description |
| --- | --- | --- | --- | --- |
| `A` | Input | `[M, K]` | FP16 | Input grouped by local expert and source rank. |
| `B` | Input | `[L, K, N]` | FP16 | One set of weights per local expert. `transB` controls the physical layout. |
| `tokensPerExpert` | Input | `[RankSize, E]` | INT32 | Entry `i`, `j` counts the tokens that source rank i assigns to expert j. |
| `C` | Output | `[M, N]` | FP16 | Valid results returned to this rank. |

The expert-side input `A` and returned result `C` are both described with `M` rows because the sample data generator uses balanced routing. With non-uniform routing, the expert input row count is the total received by local experts, while the returned result row count is the total originally sent by this rank.

## Constraints

- The scripts run on a single host. CSV regression tests support 2, 4, 8 or 16 NPUs. Individual cases support 2 to 16 NPUs. Devices must be able to access one another through SHMEM. List distinct device IDs in ascending order.
- M, N and K must be positive integers in the `uint32_t` range. A always uses row-major storage. Store B as `[K, N]` for `transB = 0` (default) or `[N, K]` for `transB = 1`.
- For both layouts, the script generates the ACLNN reference from untransposed inputs first, which requires `K, N ≤ 65535`. The limits below apply to the 1 GiB SHMEM data region on each NPU. Inputs, outputs, synchronization flags, workspace and reference data require additional memory.
- `local_experts` defaults to 2 and must be a positive integer. `RankSize × local_experts` must fit in `uint32_t`. M must be divisible by `RankSize`. All ranks use the same nonnegative count table, with each row summing to M. The row order in A must match the counts.
- Symmetric memory is partitioned by destination rank. The shared data must satisfy `2 × RankSize × M × N < 1073741824` bytes. The sample allocates A to the required capacity and fills unused rows with zeros.

## Build, run and verify

### Build and run one case

Run the commands from the repository root in Bash. Follow the [repository README](../../README_en.md) to prepare a CANN toolkit, PyTorch and `torch_npu` environment for the target hardware. If a compatible SHMEM installation is available, source its `install/set_env.sh` first.

```bash
source "${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"
source examples/utils/setup.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import torch, torch_npu, numpy, scipy'
bash examples/grouped_matmul_alltoallv_small_m/scripts/build.sh /tmp/catccos-build
run_root=$(mktemp -d /tmp/grouped_matmul_alltoallv_small_m.XXXXXX)
CATCCOS_SEED=2026 bash examples/grouped_matmul_alltoallv_small_m/scripts/run.sh 0,2 32 257 255 \
    /tmp/catccos-build/bin "$run_root/case"
```

The target is `dav-c220`. Start with an empty build directory and use a new directory after changing the source, CANN, SHMEM or hardware. Keep the entire `bin/` directory, including `libgrouped_matmul_alltoallv_small_m_impl.so`.

### Run a CSV batch

```bash
bash examples/grouped_matmul_alltoallv_small_m/scripts/run.sh 0,2 /tmp/catccos-build/bin
```

The columns in [scripts/test_shapes.csv](scripts/test_shapes.csv) are `M,K,N,transB,local_experts,seed`. Each row supplies the seed for its data. Custom cases take `M N K` in that order and use random data by default. Set `CATCCOS_SEED=2026` to reproduce a case in the same environment.

```text
run.sh device_id_list [bin_dir [new_output_dir]]
run.sh device_id_list M N K bin_dir new_output_dir [local_experts [transB]]
grouped_matmul_alltoallv_small_m rank_size rank_id ip_port M N K data_path [device_id_list [local_experts [transB]]]
```

`bin_dir` defaults to `/tmp/catccos-build/bin`. If you specify `new_output_dir`, it must not exist yet. Omit it for a temporary directory in batch mode. The script sets `ASCEND_RT_VISIBLE_DEVICES` and passes local IDs `0,1,…` to the program. For direct launches, start one process per rank and use the same layout, shape and communication parameters on every rank.

`CATCCOS_PORT` defaults to 18871 and `CATCCOS_TIMEOUT` to 120 seconds per rank, excluding generation and verification time. Concurrent jobs need separate ports, output directories and idle devices.

### Verify the results

Input files are `a_gm_<id>.bin`, `b_gm_<id>.bin` and `global_tokens_per_expert_<id>.bin`. The first M rows in `output_<id>.bin` are valid. Zero padding extends the file to `RankSize × M` rows.

The script runs `gen_data_gmm_alltoallv.py gmmata --double-golden` to generate CPU FP32 and ACLNN FP16 references and `verify_result.py --golden_low` to compare results. In batch mode, each row gets a `case-<number>/` directory. The `output/` subdirectory holds the data. The files `gen-data.log`, `rank-<id>.log` and `verify-<id>.log` record generation, execution and verification, respectively. All checks should report `PASS`. Any failure returns a nonzero exit code.

## Related documentation

[`grouped_matmul_alltoallv_small_m.hpp` template](../../docs/en/api/dgemm/kernel/grouped_matmul_alltoallv_small_m.md) · [Operator overview](../../docs/en/operators.md)
