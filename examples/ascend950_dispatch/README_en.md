# Ascend 950 Dispatch

[main.cpp](main.cpp) · [简体中文](README.md)

## Overview

This sample implements dispatch for MoE expert parallelism. Each rank dynamically quantizes BF16 tokens row by row and sends them to destinations specified by the caller's top-k routing. It outputs INT8 tokens, dequantization scales and routing metadata. The caller selects the experts.

| Supported hardware | Communication |
| --- | --- |
| Ascend 950PR&950DT series products | Both MTE PUT paths use `BlockQuantizeBf16Int8`. For `M < 512`, the kernel writes directly to the destination's SHMEM receive buffer. For `M ≥ 512`, it reorders the data before sending it in blocks. |

- When a token selects multiple experts on one rank, the sender transmits X and its scale once and retains the top-k index and weight for each expert slot.
- Ranks host equal, consecutive ranges of global experts. The receiver converts global expert indices to local indices on the destination.
- Received rows follow ascending source rank order and the original token order within each source. A token occupies one row even if it selects several local experts.
- Grouping consecutive ranks lets the scheduler spread destination accesses and balance sends while preserving model routing.
- Ranks can receive different numbers of tokens, including zero. The kernel handles partial tail tiles and outputs only valid rows without appending padding tokens.
- Outputs can reference the SHMEM receive region directly or use a separate GM buffer supplied by the caller.

## Sample parameters

### Shape notation

| Symbol | Meaning |
|---|---|
| `M` | Input tokens per rank, also called BS or tokens per rank in this sample |
| `H` | Hidden dimension of each token, given by column `K` in the CSV |
| `RankSize` | Number of EP ranks, or `rankSize` |
| `T` | Top-k slots per token, or `numTopk` |
| `E` | Total number of experts, with `E/RankSize` experts on each rank |
| `N` | Tokens actually received by this rank, or `rankPrefixMatrix[RankSize-1, rankIdx]` |
| `O` | Output buffer capacity in tokens, or `numOutputTokens`. This sample sets `O=N` |
| `S` | Copies this rank sends, given by `sum(numTokensPerRank)` including copies sent to itself |

These names correspond to `DeviceOp::Arguments`. The interface passes data pointers as `GM_ADDR`.
The table lists the element types those pointers address. Two-dimensional tensors use contiguous row-major storage with no padding between GM rows.

### Inputs

| Parameter | Direction | Shape | Type | Description |
|---|---|---|---|---|
| `ptrX` | Input | `[M,H]`, RowMajor | BFLOAT16 / `bfloat16_t` | Original local token features, quantized independently by row |
| `ptrTopkIdx` | Input | `[M,T]`, RowMajor | INT64 / `int64_t` | Global expert indices per token in `[0,E)` |
| `ptrTopkWeights` | Optional input | `[M,T]`, RowMajor | FLOAT32 / `float` | Weights for each top-k slot when `hasTopkWeights=true`, as in this sample. The operator transfers these with the routing metadata without multiplying them into X |
| `ptrNumTokensPerRank` | Input | `[RankSize]` | INT32 / `int32_t` | Tokens sent to each destination after deduplicating token–rank pairs |
| `ptrIsTokenInRank` | Input | `[M,RankSize]`, RowMajor | UINT8 / `uint8_t` | A nonzero value routes the token to the corresponding rank. The generator uses 0 and 1 |
| `ptrRankPrefixMatrix` | Input | `[RankSize,RankSize]`, RowMajor | INT32 / `int32_t` | Rows represent sources and columns represent destinations. `[s,d]` counts all tokens sent to d by sources 0 through s inclusive. All ranks use the same matrix |

The caller must supply consistent routing tensors and counts. The operator does not derive the mask or global prefix from `ptrTopkIdx` on the device.
Python generates the binary files in advance. BF16 input files store the raw bits as `uint16_t`.
The device interprets those bits as `bfloat16_t` without numerical conversion.

### Outputs

| Parameter | Direction | Shape | Type | Description |
|---|---|---|---|---|
| `ptrRecvX` | Output | `[O,H]`, RowMajor | INT8 / `int8_t` | Received quantized tokens. The first N rows are valid |
| `ptrRecvScales` | Output | `[O]` | FLOAT32 / `float` | One dequantization scale per row. Approximate the original values with `x = recv_x * recv_scale` |
| `ptrRecvTopkIdx` | Output | `[O,T]`, RowMajor | INT64 / `int64_t` | Slots targeting this rank contain local expert indices. Other slots contain -1 |
| `ptrRecvTopkWeights` | Optional output | `[O,T]`, RowMajor | FLOAT32 / `float` | When enabled, slots targeting this rank retain their weights. Other slots contain 0 |
| `ptrRecvSrcIdx` | Output | `[O]` | INT32 / `int32_t` | Original input row index within the source rank. Use the receive segments and prefix to identify the source rank. This index is local to that source |

Routing determines the number N of valid output rows, which may vary by rank. If `O>N`, the operator leaves the tail untouched.
Multiple expert matches on one rank retain multiple top-k slots but occupy only one `recv_x` row.

### Attributes and scheduling parameters

| Parameter name | Category | Type | Meaning and constraints |
|---|---|---|---|
| `gemmShape` | Attribute | `Catlass::GemmCoord` | `{M,1,H}` describes the token matrix. This operator performs no GEMM |
| `commBlockShape` | Attribute | `Catlass::MatrixCoord` | `{commBlockM,H}` limits the rows per communication block and UB tile |
| `rankIdx` | Attribute | `uint32_t` | Local rank ID in `[0,RankSize)` |
| `rankSize` | Attribute | `uint32_t` | EP communicator size in `[1,128]` for this sample. The project's `MAX_RANK_SIZE` limits UB routing table capacity |
| `groupSize` | Attribute | `uint32_t` | Number of consecutive ranks in a group, in `[1,RankSize]`. The last group may be smaller |
| `commInterval` | Attribute | `uint32_t` | Positive integer. In the reorder path, each destination window per round holds up to `commInterval × ceil(AIV count/RankSize)` communication blocks and at most M rows. The direct path ignores this setting |
| `numTopk` | Attribute | `uint32_t` | T, subject to `1 <= T <= min(RankSize,128)` |
| `numExperts` | Attribute | `uint32_t` | E, set to `RankSize × expertsPerRank` with `expertsPerRank>0` |
| `numOutputTokens` | Attribute | `uint32_t` | O, the output capacity. The caller must provide space for at least N rows. This sample sets O to N |
| `hasTopkWeights` | Attribute | `bool` | Whether to transfer top-k weights. Always true in this sample |

## Constraints

- Use the same M, H, T, E, grouping, scheduling settings and kernel on all ranks. This sample requires a uniform input row count M.
- `M>0`, `H>0` and `commBlockM>0`. `commBlockM` may exceed M. The kernel clips the final block to the remaining rows.
- `RankSize*M` must fit in `uint32_t`. Routing counts and prefixes must also fit in INT32. SHMEM allocations must fit in the available heap.
- H does not require 32-byte alignment. Quantization requires `2048 + 11*roundUp(H,128) + 32` bytes of UB,
  which must fit in `Catlass::Arch::Ascend950::UB_SIZE` (248 KiB). Use `BlockQuantizeBf16Int8::CanImplement(H)` to check.
- Inputs must be finite BF16 values. An all-zero row produces all-zero INT8 values and a zero scale. For other rows, `127/max(abs(x))` must be representable in FP32.
- Expert indices, mask, per-destination counts and global prefix must describe the same routing. Reserving extra capacity cannot correct inconsistent routing.
- Group scheduling changes only access order and work distribution. Hotspots on individual ranks or groups may remain, and some shapes may leave cores idle.
- Use the same kernel for the whole communication round. The direct and reorder kernels have different synchronization stages.

## Build, run and verify

Set up CANN/Bisheng, SHMEM and Python 3, then run these commands from the **CATCCOS repository root**. The build script calls `examples/utils/setup.sh` to configure dependencies.

```bash
bash examples/ascend950_dispatch/scripts/build.sh

# Functional test on 8 NPUs
bash examples/ascend950_dispatch/scripts/run.sh 0,1,2,3,4,5,6,7

# Functional test on 16 NPUs
bash examples/ascend950_dispatch/scripts/run.sh \
  0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

For each row of `scripts/test_shapes.csv`, `run.sh` calls `get_data.py` to generate inputs and references,
launches the native program on each rank and runs `verify.py` to check all five outputs.
The data goes to `examples/ascend950_dispatch/out/`. Each new shape replaces the binary test files in that directory.

### Custom shapes and verification

Edit or add rows in `scripts/test_shapes.csv` to change the functional test shapes. The table describes each column.

| Column | Meaning |
|---|---|
| `M` | Input tokens per rank |
| `K` | Hidden dimension H |
| `group_size` | Ranks per group |
| `top_k` | Expert slots T per token |
| `experts_per_rank` | Experts per rank. Multiply by `RankSize` to obtain the total expert count |
| `comm_block_m` | Maximum rows per communication block or UB tile |
| `comm_interval` | Blocks per window in each round of the reorder path |
| `route_mode` | `balanced` (default), `duplicate` (a token selects multiple experts on one rank) or `skewed` (all destinations in the first group, other ranks receive zero tokens) |

Functional cases cover BS values of 1, 2, 4, 8, 12, 16, 20, 24, 28 and 32, unaligned hidden dimensions, the algorithm switch at 511/512/513 and imbalanced routing.
The script checks `recv_x`, `recv_topk_idx`, `recv_topk_weights` and `recv_src_idx` bit for bit.
It checks `recv_x_scales` in FP32 with a relative tolerance of `1e-5` and zero absolute tolerance. All-zero inputs must produce a zero scale.

## Data layout and synchronization

The [scheduler](../../docs/en/api/comm/block/comm_block_scheduler_dispatch.md) derives send counts and write offsets from the same routing data. For source `s` and destination `d`, `prefix[s,d]` counts rows from sources 0 through s inclusive. Source s writes to `[prefix[s-1,d], prefix[s,d])`, starting at 0 for s = 0. If multiple experts on a destination match one token, the sender transmits that token once and retains all matching slots.

The [communication block](../../docs/en/api/comm/block/comm_block_dispatch.md) stores features, scales, expert indices, weights and original row numbers separately. Outputs may reference the symmetric receive region directly or be copied to separate GM. With direct references, wait until consumers finish reading before reusing the receive region.

### Symmetric memory requirements

Reserve a 1 GiB SHMEM heap per rank. Allocate the following regions according to the actual shape. `roundUp(x, 32)` rounds up to a multiple of 32 rows. Valid rows have no padding between them.

| Region | Reserved rows | Bytes per row |
| --- | --- | --- |
| Receive | `roundUp(RankSize × M, 32)` | `H + 12 × T + 8` |
| Reorder | 0 for direct sends, otherwise `roundUp(M × T, 32)` | `H + 12 × T + 8` |
| Quantization | `roundUp(M, 32)` | `H + 4` |

Reserve the receive region for the worst case. Each region must start at the same offset on every rank even when actual receive counts differ. Quantization inputs and scales must not overlap the active receive region.

## Performance testing

Verify numerical accuracy first. From the repository root, load matching CANN and SHMEM environments and confirm that `msprof` is available. The example uses 16 NPUs on one host. Use a new directory for the test.

```bash
source 3rdparty/shmem/install/set_env.sh
RUN_DIR="./tmp/dispatch_$(date +%Y%m%d-%H%M%S)"
python3 examples/ascend950_dispatch/scripts/run_perf.py run --ep 16 --output "$RUN_DIR"
# Recalculate the summary from saved samples only
python3 examples/ascend950_dispatch/scripts/run_perf.py summarize "$RUN_DIR" --output "$RUN_DIR/performance.csv"
```

| Parameter | Meaning |
| --- | --- |
| `--ep`, `--devices` | Number of NPUs and device list. The default uses consecutive IDs starting at 0. |
| `--group-size` | NPUs per communication group. Defaults to 4 and must divide EP evenly. Order devices to match the actual topology. |
| `--iters` | Iterations per test. Use at least 100. |
| `--op-pattern` | Task matching rule. Matches dispatch by default. |

[run_perf.py](scripts/run_perf.py) uses balanced routing and shapes independent of the functional CSV. For each rank, it reads `Task Duration(us)` from `op_summary*.csv` and averages the fastest 70 of the final 100 iterations. It then averages the per-rank means. Percentiles use all selected samples across ranks. If no results appear, check `node_0/tprs_<M>/rank_<r>.log` and the exported task names.

`performance.csv` assumes a logical payload of `M × 3584 × 8` bytes per rank, including local routes and excluding metadata. It computes bandwidth as `payload × 10⁶ / mean duration (μs) / 1024³` and utilization is computed against the 196 GiB/s theoretical link reference for the Ascend 950PR&950DT series products target platform, not as a cross-platform measurement guarantee. Use the same EP settings, routing, quantization type and timing scope when comparing runs.

For performance runs, the script fixes top-k at 8 and the expert count at 384. Choose an EP size from 8 to 128 that divides 384 evenly. For example, `--ep 12 --group-size 4 --tprs 256` tests 256 tokens per rank with three groups and 32 experts per rank. Select devices that match the physical groups. The `--master` address defaults to `tcp://127.0.0.1:27029` and `--timeout` defaults to 1800 seconds per shape.

The reported mean describes the selected kernel samples. It excludes compilation, input generation and SHMEM initialization. Use a separate measurement for end-to-end latency or physical link utilization, especially when several experts on one rank share a single token transfer.

## Related documentation

[Operator overview](../../docs/en/operators.md) · [`ascend950_dispatch.hpp` template](../../docs/en/api/comm/kernel/ascend950_dispatch.md) · [`ascend950_dispatch_direct.hpp` template](../../docs/en/api/comm/kernel/ascend950_dispatch_direct.md)
