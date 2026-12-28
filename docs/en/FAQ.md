# Frequently Asked Questions

[简体中文](../zh/FAQ.md)

[Documentation Index](../README_en.md) · [Operator List](operators.md) · [C++ Quick Start](quickstart.md)

Run these commands from the CATCCOS repository root. When troubleshooting a multi-rank job, keep logs for every rank and identify the first process and step to fail.

## Environment and Build

### Which example should I build on Ascend 950?

Use `npu-smi info` to check the device model and idle NPUs, then select the platform and transport in the [operator list](operators.md). On Ascend 950PR or 950DT, start with [MatMul + ReduceScatter on two NPUs](../../examples/ascend950_matmul_reduce_scatter/README_en.md). Its script passes `-soc_type Ascend950` to SHMEM and `-DCATLASS_BISHENG_ARCH=a5` to CMake. Look for `Ascend950 kernel arch (dav-c310)` in the configuration log.

### What if CMake cannot find bisheng or standard C++ headers?

Source `set_env.sh` from the CANN installation in use and check `ASCEND_HOME_PATH`. The project searches that directory for `tools/bisheng_compiler/bin/bisheng` and `compiler/ccec_compiler/bin/bisheng`. When configuring CMake manually, specify the compiler with `-DCCEC=/path/to/bisheng`. If you see `cstdint file not found`, run `bisheng -v -E -x c++ /dev/null` to check the selected GCC and header paths. Verify that the matching C++ standard library development package is installed. See the [environment requirements](../../README_en.md).

### Why is the old SHMEM installation still loaded after changing the SoC or RDMA backend?

[setup.sh](../../examples/utils/setup.sh) prefers a valid `SHMEM_HOME_PATH` and then reuses the installation in the repository. An existing installation can cause new build options to be ignored. Compare the commit recorded in the parent repository, the checked-out submodule, and the actual SDK.

```bash
git rev-parse HEAD:3rdparty/shmem
git submodule status 3rdparty/shmem
sdk="${SHMEM_HOME_PATH:-$PWD/3rdparty/shmem/install}"
printf '%s\n' "$sdk"
grep -E '^(SOC Type|Commit Id|RDMA Backend)' "$sdk/version.info"
```

When switching platforms or backends, select the matching SDK and rebuild the example in the same environment. For `SHMEM SDK differs`, compare the SDK loaded by the run script with the `version.info` snapshot saved at build time. Some scripts source `3rdparty/shmem/install/set_env.sh` directly, so check that path too.

## Initialization and Execution

### What if a multi-rank job hangs at startup or reports `aclshmemx_init_attr failed`?

1. Check device availability with `npu-smi info`. Check the rank ID, device mapping, and total rank count for each process. If a rank exited early, address its first error.
2. Across hosts, make sure all nodes use the same address and port for rank 0 and that other nodes can reach that address. Run `ss -ltn` on the rank 0 host to check for port conflicts before startup and a listening socket afterward.
3. For [Hierarchical AllToAll](../../examples/ascend950_hierarchical_alltoall/README_en.md), local device IDs on each node must be consecutive starting at 0. Set `GROUP_SIZE` at build time and runtime to the number of participating NPUs per host. Groups must match actual communication domains. Rerun with `SHMEM_LOG_LEVEL=INFO` and find the earliest `[shmem]` error across the rank logs.
4. If initialization succeeds but later rounds hang, check completion waits before send slot reuse, the order in which ranks enter barriers, and receive markers. See [Synchronization](design/synchronization.md).

### Why are cases skipped or shapes rejected after changing the rank count?

Check the example's CSV header and per-rank input definitions. The common `M,K,N` column order may differ from the executable's argument order. For [QuantMatmul + AllToAll](../../examples/ascend950_quant_matmul_alltoall/README_en.md), `K` must be a multiple of 32, `N` must be divisible by `RankSize`, and `N/RankSize` must be aligned to 256 columns for MX or 128 columns for BF16. For MX on eight ranks, `N=1024` gives only 128 columns per rank. With `N=2048`, each rank gets 256.

## Accuracy and Performance

### How do I confirm that accuracy checks passed?

Check how many cases actually ran, each rank's exit status, and the comparison results. Neither `[SKIP]` nor `[SKIP VERIFY]` counts as a pass. Check two details in the output.

- [MatMul + ReduceScatter](../../examples/ascend950_matmul_reduce_scatter/README_en.md) joins each rank's rows into one `output.bin`. For examples with separate outputs, compare every `output_<rank>.bin` with its matching reference.
- If the size matches but values differ, check the split axis, source order, and output type. For MX inputs, also check scale grouping, packing order, and the storage layout of B. For example, using a reference split along M for the [MXFP8 example split along N](../../examples/ascend950_mxfp8_matmul_alltoall/README_en.md) gives the same element count in a different order.

### Why does the script report a time so different from end-to-end latency?

Check whether timing includes data generation, initialization, and synchronization. Match the rank count, device mapping, shapes, routing, warmup, and sample counts. For example, the [Dispatch performance test](../../examples/ascend950_dispatch/README_en.md) reads `Task Duration(us)` from `op_summary*.csv` exported by `msprof`. It takes the fastest 70 of the last 100 samples on each rank, averages them per rank, then averages across ranks. This filters out slow samples. Review the raw records and the slowest rank to analyze tail latency. If exports are missing, check the corresponding `rank_*.log` files and profiler output directory.
