# DeepEP MegaMoE DSL

This single-node example follows the MegaMoE implementation in `ops-deepep`.
It supports A8W4 routed experts on 1–8 cards and 0–8 A8W8 shared experts per card.
A single MIX kernel launch handles all computation and communication from input packing through Unpermute.
Combine returns BF16 results directly (`COMBINE_NO_QUANT`).

The kernel takes prequantized FP8 E4M3 inputs, FP4 E2M1 routed expert weights, and FP8 E4M3FN shared expert weights.
Each group of 32 elements shares one E8M0 scale.

The [`host/`](host/) package handles layouts, weight packing, workspace allocation, compilation, and launch.
The [`validation/`](validation/README_en.md) package provides the CPU reference and accuracy checks.

Throughout this guide, `B` is the actual token count per card, `H` is `hidden`, `I` is `intermediate`, and `K` is `topk`.
`W` is the number of cards in the expert parallel (EP) group. Each card has `E` routed experts, `S` shared experts,
and `A` AI Core (AIC) groups.

## Routed experts

Each vector core (AIV) uses double buffering to pack the data and scales for its assigned tokens.
Once all ranks have published their route counts with the current epoch and finished preparing inputs,
they perform a handshake before Count/Prefix. `B` determines how Dispatch fetches tokens and whether
routed GMM2 runs one wave behind GMM1.

| Tokens per card `B` | Dispatch | Routed GMM2 |
| --- | --- | --- |
| `1 <= B <= 256` (Decode) | Use prefix sums to locate the first row, then fetch rows in source rank order | Same wave |
| `257 <= B < 512` (Prefill) | Fetch rows according to each processing element's quota | Same wave |
| `B >= 512` (Prefill) | Fetch rows according to each processing element's quota | One wave behind, with a final pass to finish the last wave |

Routed GMM1 pairs `[gate128, up128]` for all values of `B`. GMM1 and GMM2 each distribute tiles across
cores in round-robin order and reuse the same buffer slots on AIV0 and the AIC.
AIV0 expands FP4 weights to FP8 at `1/64` of their original value. Its two unified buffer (UB) output slots
each hold 64 KiB, with 256-byte vectors from the two slots interleaved in memory.
AIV0 packs the expanded weights contiguously into L1, cycling through four 64 KiB weight slots.
The AIC multiplies the result by 64 on writeback to compensate for the scaling.

The scheduler counts routed work in M256 blocks. A final block of fewer than 256 rows counts as one block
for that expert. With `T = ceil_div(2 * A, I / 128)`, the [default wave budget](policy.py) is as follows.

| Condition | Maximum M256 blocks per wave |
| --- | --- |
| Decode with `S = 0` or `B < A` | `2 * T` |
| Decode with `S > 0` and `B >= A` | `max(2 * T, min(E, 2 * A))` |
| Prefill | `max(T, ceil_div(A, ceil_div(H, 256)))` |

Set `m_groups_per_wave` to override this budget. AIV1 uses separate UB regions for Dispatch,
SwiGLU and MX quantization, and Combine. It waits for GMM1's FIX writeback before reading gate and up,
and for GMM2's FIX writeback before publishing the ready count for Combine.
After Combine, the ranks perform a second handshake. Unpermute then accumulates the weighted results
in the original top-k slot order.

## Shared experts

Set `num_shared_experts=S` to enable shared experts. The default is 0.
Each shared expert processes all `B` local tokens and uses the same SwiGLU clamp and MXFP8 quantization
as the routed experts after GMM1.

In both Decode and Prefill, shared GMM1 starts while the AIVs prepare the routed inputs.
The AICs prefetch native FP8 weights directly from global memory (GM) into L1.
Once all AICs finish shared GMM1, AIV1 interleaves shared SwiGLU and quantization with routed work.

Each AIC finishes its routed work and waits for AIV0 to release the L1 weight slots and for all shared
activations to be ready. It then runs its assigned shared GMM2 tasks. Writeback can overlap with the final
cross-rank handshake. Unpermute waits for every AIC to finish shared GMM2.
In Decode, the N tile widths for shared GMM1 and GMM2 are 192 and 224, respectively.
In Prefill, both use 256. The last tile uses the remaining columns.

`experts_per_rank`, top-k IDs, and `max_output` apply only to routed experts.
Unpermute accumulates the weighted routed results in FP32 in slot order, adds each local shared expert's
BF16 result in expert order, then rounds the sum to BF16.

## Kernel arguments

In the tables below, `x↑n` means `x` rounded up to a multiple of `n`.
The kernel entry point is `mega_moe(*routed, rank, _layout, shared_tensors)`.
Pass the 30 tensors in `routed` in the order specified by `TENSOR_NAMES`.
Pass `None` for `shared_tensors` when shared experts are disabled.

### Caller inputs

| Argument | Role | Shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `data_bytes` | Input | `(B, H)` | `uint8` | Prequantized FP8 E4M3 bytes in `RowMajor` layout |
| `scale_bytes` | Input | `(B, H/32)` | `uint8` | One E8M0 scale per 32 elements |
| `topk_ids` | Input | `(B·K,)` | `int32` | Global expert IDs flattened by token, then slot. `MegaMoELauncher.set_inputs` also accepts `(B, K)` and flattens it. |
| `topk_weights` | Input | `(B, K)` | `float32` | Routing weights normalized per token by the caller and used directly by Unpermute |
| `weights` | Weight | `(E+1, I·H+256)` | `int8` | FP4 NZ weights from `prepare_gmm1_weights`. The last row and padding contain sentinels. |
| `weight_scales` | Weight | `(E+1, 2I·(H/32)+256)` | `uint8` | GMM1 E8M0 scales |
| `weight2` | Weight | `(E+1, I·H/2+256)` | `int8` | FP4 NZ weights from `prepare_gmm2_weights` |
| `weight_scales2` | Weight | `(E+1, H·(I/32)+256)` | `uint8` | GMM2 E8M0 scales |
| `rank` | Input | Scalar | `int32` | Current rank |
| `_layout` | Input | — | `FusedLayout` | Compile-time layout created by `mega_moe_layout` and shared by the host and kernel |
| `shared_tensors` | Weights and workspace (optional) | See below | `SharedExpertTensors` | Local tensors supplied when `S > 0` |

Both routed layers use FP4 weights packed by N256 panel, K512 window, then N128 subpanel.
Within each N256 panel, the E8M0 scales are ordered by group of 64 input elements, output column,
then the two scales within each group. GMM1 interleaves gate and up weights and scales in groups
of 128 columns before packing.

`shared_tensors` contains eight local tensors. Their keys in `MegaMoELauncher.tensors` have the prefix `shared_`.

| Field | Shape | dtype | Purpose |
| --- | --- | --- | --- |
| `weight1` / `scale1` | `(S, 2I·H)` / `(S, 2I·H/32)` | `uint8` | Shared GMM1 FP8 NZ weight bytes and E8M0 scales |
| `weight2` / `scale2` | `(S, H·I)` / `(S, H·I/32)` | `uint8` | Shared GMM2 FP8 NZ weight bytes and E8M0 scales |
| `gate_up` | `(S·B, 2I)` | `bfloat16` | Shared GMM1 output with gate in the first half and up in the second |
| `quant_data` / `quant_scales` | `(S·B, I)` / `(S·B, I/32)` | `uint8` | FP8 data and E8M0 scales after quantizing the shared SwiGLU output |
| `result` | `(S·B, H)` | `bfloat16` | Shared GMM2 results ordered by shared expert, then token |

### Output and workspace

Let `R = max_output + 3`. `MegaMoELauncher` allocates the following output and routed workspace tensors.
All ranks must allocate the five symmetric SHMEM windows marked † in the same order and with matching shapes
and dtypes. The launcher follows [`workspace_specs`](host/workspace.py), allocating `rank_sync`, `packed`,
`route_counts`, `routes`, and `expanded` in that order.

| Argument | Role | Shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `output` | Output | `(B+3, H)` | `bfloat16` | Final token outputs in the first `B` rows. The last three rows retain their sentinels. |
| `packed` † | Workspace | `(capacity, record_bytes)` | `uint8` | Packed token records. The kernel receives an `int32` view of shape `(capacity, record_bytes/4)`. |
| `route_counts` † | Workspace | Decode `(W+1, E↑8)`, Prefill `(E+1, W)` | `int32` | Epoch in the high 8 bits and route count in the low 24 bits |
| `expert_counts` | Workspace | `(A, E↑8+8)` | `int32` | Valid row counts per expert after clipping to `max_output`, one copy per AIC |
| `routes` † | Workspace | `(W·E+1, capacity↑8)` | `int32` | Routing indices |
| `prefix` | Workspace | `(A, (W·E)↑8+8)` | `int32` | Full prefix sums in local expert order, then source rank order, one copy per AIC |
| `count_ready` | Workspace | `(A, 16)` | `int32` | Column 0 indicates when counts are ready. `[0, 1:4]` counts cores that have finished shared GMM1, activation quantization, and GMM2. |
| `data` / `scales` | Workspace | `(R, H)` / `(R, H/32)` | `uint8` | Quantized inputs and scales fetched by Dispatch |
| `metadata` | Workspace | `(R, 8)` | `int32` | Source rank, token, and slot in the first three columns for the return transfer in Combine |
| `dispatch_ready` / `activation_ready` / `quant_ready` / `gmm2_ready` | Workspace | `(E+1, (⌈max_output/256⌉+1)·16)` | `int32` | Stage readiness counters with a final guard row |
| `gate_up` | Workspace | `(R, 2I)` | `bfloat16` | Routed GMM1 output with gate and up interleaved in groups of 128 columns |
| `gmm1_ready` | Workspace | `(A+1, 16)` | `int32` | Passed as `gmm_issued_counts`. The first two columns count GMM1 tiles and GMM2 slices issued by each core. |
| `activation` | Workspace | `(R, I)` | `bfloat16` | Routed BF16 SwiGLU output, written only with `debug_intermediates=True` |
| `quant_data` / `quant_scales` | Workspace | `(R, I)` / `(R, I/32)` | `uint8` | MXFP8 activations and scales |
| `gmm2_output` | Workspace | `(R, H)` | `bfloat16` | GMM2 output |
| `expanded` † | Workspace | `(B·K+3, H)` | `bfloat16` | Expert outputs returned by Combine. The last three rows retain their sentinels. |
| `rank_sync` † | Workspace | `(sync_words(2·A), 1)` | `int32` | Cross-rank handshake buffer initialized in place by `host.workspace.initialize_rank_sync` |

Each `packed` record occupies `record_bytes = H↑256 + (H/32)↑32` bytes. Scales begin at byte offset `H↑256`.
Validation ignores padding within each record.

`initialize_workspace` zeros the active route counts, readiness counters, and first `B·K` rows of `expanded`.
It initializes `rank_sync` for the first epoch and leaves sentinels in the guard regions.
Consecutive handshakes alternate between two sets of signal slots in `rank_sync` so that a peer can
still read the previous count after the next handshake starts.
Before each validation launch, the runner writes additional sentinels to check that the kernel resets
the counters and any slots that clipping might leave unwritten.

## Supported configurations and limits

- This single-node example uses `1 <= W <= 8`. The input capacity must satisfy `1 <= B <= capacity < 2^24` and defaults to `B`.
- Use `E >= 1` and `1 <= K <= W·E`. Each token must have `K` distinct expert IDs in `[0, W·E)`.
  `set_inputs` checks the dtype, shape, and values of `topk_ids` before each copy. For direct kernel calls,
  run `host.launcher.validate_launch_inputs` after each input update.
- `H` must be a positive multiple of 64 up to 8192. `I` must be a positive multiple of 128. `S` ranges from 0 to 8.
- `clamp_limit` must lie in `(0, FLOAT32_MAX]`. By default, no clamp applies. With a limit of `L`, gate has an upper bound of `L` and up is clamped to `[-L, L]`.
- Each of `W·E·capacity`, `B·K·H`, `max_output·2I`, `R·H`, and `S·B·max(H, 2I)` must be less than `2^31`.
  The same limit applies to the FP4 weight size in bytes per routed expert per layer.
  The default `max_output` is `W·capacity·min(K, E)`. With this default and the V4 Pro EP8 configuration below,
  the limit on `R·H` requires `capacity <= 6241`.
- Each AIC group has two AIVs (`layout.aiv_jobs == 2 * workers`). All ranks must use the same layout,
  AIC group count, heap size, initial epoch, and launch order. Preserve `route_counts` and `rank_sync`
  between consecutive launches with the same layout. Reinitialize them when changing layouts.
- `--heap-size` defaults to 256 MiB per card. `host.workspace.symmetric_bytes(layout, workers)` returns the total
  size of the five symmetric windows. If the heap is too small, `MegaMoELauncher` reports the required byte count.
  For V4 Pro with EP8, 32 AIC groups per card, and `capacity = B = 4096`, the windows alone need about 371 MiB per card.
  For example, set `--heap-size $((1<<30))`.

## Code organization

```plain
./mega_moe
├── mega_moe.py               # MIX kernel, TENSOR_NAMES, and command-line entry point
├── prepare.py                # Pack, Route, counter reset, and Count/Prefix
├── dispatch.py               # Fetch tokens from source ranks into local workspace
├── communication.py          # AIV1 scheduling for Dispatch, activation, quantization, GMM2 completion, and Combine
├── events.py                 # Pipeline events for the fused kernel
├── compute.py / gmm.py       # GMM1, GMM2, and the L1/L0 pipeline
├── weight_prologue.py        # FP4 weight expansion
├── activation.py             # SwiGLU and MX quantization for routed and shared experts
├── combine.py                # Return expert outputs to their source ranks
├── unpermute.py              # Merge expert outputs using top-k weights
├── shared_experts.py         # Local FP8 projections, synchronization, and shared workspace shapes
├── layouts.py                # FusedLayout and stage layouts used by host and kernel
├── policy.py / constants.py  # Host buffer planning and constants
├── schedule.py               # Work distribution and wave scheduling
├── protocol.py               # Synchronization protocols
├── host/                     # Host-side utilities
│   ├── tensor_utils.py       #   TLA tensor conversion and AIC group queries
│   ├── layout.py             #   Build FusedLayout from model dimensions with mega_moe_layout
│   ├── weights.py            #   Pack routed NZ weights and shared FP8 weights
│   ├── workspace.py          #   Workspace shapes, initialization, symmetric windows, and sentinels
│   ├── offline.py            #   Offline compilation arguments and TLA IR export
│   ├── launcher.py           #   Compilation, process groups, SHMEM, and kernel launch
│   └── benchmark.py          #   Performance measurement
├── validation/               # Command-line implementation, CPU reference, and checks
└── README_en.md
```

| File | Responsibility |
| --- | --- |
| [**`mega_moe.py`**](mega_moe.py) | Kernel and command-line entry points. Import `mega_moe` and `TENSOR_NAMES` from this module for direct kernel calls. |
| [**`host/`**](host/) | Layouts, weight packing, workspace allocation, compilation, launch, and timing. Use `mega_moe_layout` and the packing functions in `host/weights.py` for direct calls. |
| [**`validation/`**](validation/README_en.md) | Input generation, independent CPU reference, accuracy checks, and command-line implementation. |
| `layouts.py` / `policy.py` / `constants.py` | Layouts, host buffer planning, and constants. |
| `schedule.py` / `protocol.py` | Work distribution and synchronization. |

Host-side TLA tensor helpers live in `host/tensor_utils.py`.

## Input and weight packing

Store the prequantized inputs `data_bytes` and `scale_bytes` as `torch.uint8`.
Call [`pack_weights`](host/weights.py) once after each weight update.
The table shows shapes before packing. `(N, D)` is `(2I, H)` for GMM1 and `(H, I)` for GMM2.
Along the `N` dimension of the original GMM1 weights and scales, the first `I` entries correspond to gate
and the remaining `I` entries to up.

| Experts | Weight shape and dtype | E8M0 scale shape and dtype |
| --- | --- | --- |
| Routed | `(E, N, D/2)`, FP4 bytes in `torch.uint8` or `torch.int8` | `(E, N, D/64, 2)`, `torch.uint8` |
| Shared | `(S, N, D)`, `torch.float8_e4m3fn` | `(S, N, D/64, 2)`, `torch.uint8` or `torch.float8_e8m0fnu` |

For routed experts, `pack_weights` also accepts the tensor pair returned by `prepare_nz_weights`.
When shared experts are enabled, use the same shared weights and scales on every rank.

Accuracy checks enable `debug_intermediates` to write the BF16 `activation` tensor and update `activation_ready`.
Smoke tests, benchmarks, and the default layout for direct calls disable these two writes.

## Usage examples

Follow the [dependency and build instructions](../../README.md#dependencies-and-build) and run the examples from
`python/tla_dist_dsl`. The command-line interface requires PyTorch and NumPy. Running on an NPU also requires
`torch_npu` and a `shmem` Python package that matches the runtime library.

### Command-line arguments

```text
mega_moe.py [-h] [--tokens TOKENS] [--hidden HIDDEN] [--intermediate INTERMEDIATE]
            [--experts-per-rank EXPERTS_PER_RANK] [--num-shared-experts NUM_SHARED_EXPERTS]
            [--topk TOPK] [--clamp-limit CLAMP_LIMIT] [--pattern {balanced,random,skewed}]
            [--seed SEED] [--block-num BLOCK_NUM] [--device DEVICE] [--heap-size HEAP_SIZE]
            [--world-size WORLD_SIZE] [--capacity CAPACITY] [--ranks-per-node RANKS_PER_NODE]
            [--max-output MAX_OUTPUT] [--m-groups-per-wave M_GROUPS_PER_WAVE] [--input-dtype {fp8}]
            [--repeat REPEAT] [--epoch EPOCH] [--skip-golden] [--iters ITERS] [--warmup WARMUP]
            [--cache-dir CACHE_DIR] [--force-recompile] [--dump-tlair] [--compile-only]
```

| Argument | Default | Description |
| --- | --- | --- |
| `--tokens` / `--hidden` / `--intermediate` | `513` / `576` / `384` | Tokens per card `B`, hidden dimension `H`, and intermediate dimension `I` |
| `--experts-per-rank` / `--topk` | `3` / `2` | Routed experts per card `E` and top-k count `K` |
| `--num-shared-experts` | `0` | Shared experts per card `S` |
| `--clamp-limit` | No clamp | SwiGLU clamp limit |
| `--pattern` | `balanced` | `balanced` cycles through ranks first. `random` samples experts without replacement for each token. `skewed` selects the same experts for every token. |
| `--seed` | `20260922` | Seed for inputs and weights. Each subsequent validation iteration increments it by one. |
| `--block-num` | `-1` | Number of AIC groups. `-1` uses all Cube cores on the device and 3 groups for offline IR export or compilation. |
| `--device` | `0` | NPU device ID when `LOCAL_RANK` is unset |
| `--heap-size` | `268435456` | SHMEM heap size in bytes per rank. It must cover all five symmetric windows. |
| `--world-size` | `2` | Used only for offline export and compilation. Device runs use `WORLD_SIZE`, which defaults to 1. |
| `--capacity` | `tokens` | Input capacity per card |
| `--ranks-per-node` | `0` | Controls the order in which Prefill visits processing elements (PEs). The default cycles from the local rank. A positive value below `W` must divide `W`. |
| `--input-dtype` | `fp8` | Prequantized input format |
| `--max-output` | `W·capacity·min(K, E)` | Maximum total rows for local routed experts. Zero is valid. Excess routes are clipped, and their slots contribute zero to Unpermute. |
| `--m-groups-per-wave` | `policy.default_m_groups_per_wave` | Routed M256 block budget per wave. Must be an integer in `[1, 2^22)`. |
| `--repeat` | `2` | Number of validation or smoke-test iterations. Each iteration generates new inputs and weights. |
| `--epoch` | `0x81` | Initial handshake epoch in `0x80..0xff` |
| `--skip-golden` | off | Run a smoke test and skip the CPU reference and accuracy checks. |
| `--iters` | `0` | Number of launches to capture. A positive value selects benchmark mode and skips accuracy checks. |
| `--warmup` | `5` | Warmup launches before profiling |
| `--cache-dir` | `artifacts/deepep_mega_moe/fused-cache` | Device runs use a subdirectory per rank. `--compile-only` uses this directory directly. |
| `--force-recompile` | off | Ignore the existing kernel cache. |
| `--dump-tlair` | off | Export TLA IR and exit without initializing the NPU. |
| `--compile-only` | off | Compile the kernel offline and print the binary path. |

Offline options take precedence over device execution. If both offline options are set, the command only exports TLA IR.
On the device, `--iters > 0` runs the benchmark with one set of inputs and weights, ignoring the iteration count in `--repeat`.
For accuracy checks, keep `--iters` at `0` and omit `--skip-golden`.

### Running the example

These offline commands run without initializing the NPU.

```bash
python -m examples.mega_moe.mega_moe --help
python -m examples.mega_moe.mega_moe --dump-tlair
python -m examples.mega_moe.mega_moe --num-shared-experts 1 --dump-tlair
python -m examples.mega_moe.mega_moe --compile-only
```

Run the default single-card accuracy check with `tokens=513`. The rank and device ID both default to 0.

```bash
python -m examples.mega_moe.mega_moe
```

The following commands use the V4 Pro dimensions on eight cards.

```bash
# Check accuracy with 256 tokens per card and random routing.
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random

# Add one shared expert per card.
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random --num-shared-experts 1

# Run a smoke test without CPU reference or accuracy checks.
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --num-shared-experts 1 --skip-golden

# Benchmark with no shared experts and the default clamp. Warm up 5 times and capture 30 launches.
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 \
  --tokens 64 --seed 2026 --pattern balanced --iters 30 --warmup 5
```

To reuse a launcher on each rank, supply the local routed weights and scales `w1, s1, w2, s2`,
two shared expert `(weight, scale)` pairs, and an input sequence `steps`.
All ranks must execute the same number of iterations.

```python
from examples.mega_moe.host.layout import mega_moe_layout
from examples.mega_moe.host.launcher import MegaMoEInputs, MegaMoELauncher
from examples.mega_moe.host.weights import pack_weights

# Use the same number of AIC groups on every rank.
layout = mega_moe_layout(
    world=8, tokens=256, hidden=7168, intermediate=3072, experts_per_rank=48, topk=6,
    workers=32, num_shared_experts=1, clamp_limit=10.0,
)
# shared_l1 and shared_l2 are the (weight, scale) pairs for GMM1 and GMM2. See Input and weight packing.
weights = pack_weights(layout, w1, s1, w2, s2, shared_l1, shared_l2)
with MegaMoELauncher(layout, block_num=layout.aiv_jobs // 2, cache_dir="artifacts/deepep_mega_moe/fused-cache") as launcher:
    launcher.set_weights(weights)
    for data_bytes, scale_bytes, topk_ids, topk_weights in steps:
        launcher.set_inputs(MegaMoEInputs(data_bytes, scale_bytes, topk_ids, topk_weights))
        launcher.launch()
        output = launcher.tensors["output"][: layout.tokens].clone()  # Keep a copy of this step’s [B, H] BF16 output.
```

`MegaMoELauncher` manages SHMEM, workspace, and compiled artifacts for the local rank.
With torchrun, `RANK` identifies the rank, `LOCAL_RANK` selects the device, and `WORLD_SIZE` must match `layout.world`.
Before the first launch, the launcher waits for every rank to finish initializing its workspace.
Use the same `initial_epoch` on all ranks (default `0x81`).

`operand_specs(layout)` gives the shapes and dtypes of the inputs and packed weights.
Update inputs, launch the kernel, and read outputs on the same device stream. The next launch reuses the output buffer.
For a single launch, `run_from_tensors(layout, inputs, weights, block_num=layout.aiv_jobs // 2)` returns a copy
of the local output. To disable shared experts, omit `shared_l1` and `shared_l2` and leave `num_shared_experts`
at `0` in `mega_moe_layout`. The launcher then passes `shared_tensors=None`.

### Expected output

The default single-card accuracy check (`tokens=513`) exits with status `0` on success.
A typical result looks like this.

```text
rank=0 passed=True launches=1 input=fp8 tokens=513 shared_experts=0 gmm2_lag=True aic_groups=32 repeat=2 mixed_bad_ratio=0.000000
```

`launches=1` means one fused kernel launch per iteration. In each iteration the runner computes the fraction
of local output elements whose mixed error exceeds 0.01. `mixed_bad_ratio` reports the largest fraction
across iterations.

With `--skip-golden`, the runner skips the CPU reference and accuracy checks and prints `golden=skipped`.
For example, rank 0 on eight cards with `--tokens 256 --num-shared-experts 1 --skip-golden` prints the following.

```text
rank=0 passed=True launches=1 input=fp8 tokens=256 shared_experts=1 gmm2_lag=False aic_groups=32 repeat=2 golden=skipped
```

The benchmark example with `--tokens 64 --seed 2026 --pattern balanced --iters 30` on eight Ascend 950DT cards
produces output like this.

```text
rank=0 passed=True mode=perf tokens=64 shared_experts=0 pattern=balanced aic_groups=32 warmup=5 iters=30 rounds=15/30 rank_max_mean_us=596.0 mean_us=595.3 min_us=593.5 max_us=598.2 output_finite=True
```

The benchmark first launches the kernel once to check whether every local output value is finite (`output_finite`).
It then runs `--warmup` warmup launches and captures `--iters` launches.
Inside the profiler, each rank first performs 128 in-place `exp` operations on an `8192 × 8192` FP32 tensor
to align the device queues, then launches the fused kernel back to back.
This tensor occupies 256 MiB per rank. The reported kernel timings exclude the `exp` operations.

The benchmark keeps the last `ceil(iters / 2)` rounds. For example, `rounds=15/30` means 15 of 30 recorded
rounds contributed to the statistics. `rank_max_mean_us` averages the slowest rank's time in each retained round.
`mean_us` averages the fastest rank's time in each retained round. `min_us` and `max_us` are the extremes
across all ranks and retained rounds.

Each rank prints one line. In benchmark mode, `passed=True` means the script ran successfully.
Use the accuracy check to verify numerical results.

## Accuracy Verification of the Eight-Card Operator with the DeepSeek V4 Pro Configuration

This test checks the A8W4 routed expert operator on a single node with eight Ascend 950 cards using synthetic inputs
and weights. The [DeepSeek V4 Pro configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)
uses a hidden dimension of 7168, an expert intermediate dimension of 3072, 384 routed experts (48 per card),
a top-k of 6, and a SwiGLU clamp of 10. Add `--num-shared-experts 1` to include one shared expert per card.
Evaluating the full model requires loading the official checkpoint separately.

[`reference.make_inputs()`](validation/reference.py) generates FP8 inputs, FP4 routed expert weights, E8M0 scales,
routing indices, and routing weights for each rank. The seed starts at `20260922` by default and increases
by one per iteration. Routing defaults to `balanced`. The `random` pattern allows negative routing weights.
All three patterns normalize each token's routing weights by the sum of their absolute values.

When shared experts are enabled, all ranks use identical shared FP8 weights and scales. The host packs the raw weights
and scales into the device layout. The CPU reference computes each stage independently.

**Host memory requirements** for V4 Pro include about 12.8 GiB per process for all eight ranks' routed
weights and scales, including NZ padding and sentinels. This amounts to about 102.5 GiB across eight processes.
Allow additional memory for packed copies, workspaces, interprocess communication, and CPU reference calculations.
The CPU reference decodes one active expert at a time. Reducing `--tokens` shrinks the workspace while the
weight size stays fixed. For a smoke test, `--skip-golden` generates only local inputs and weights and skips
accuracy checks.

After installing the dependencies and building, run this command from `python/tla_dist_dsl`
to test random routing with 256 tokens per card.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random
```

In each iteration, every rank generates inputs and weights for all ranks and compares the final output
for all valid local tokens against the CPU reference. When shared experts are enabled, the runner separately
checks the local shared expert outputs. Both checks require all values to be finite. At most 5% of the elements
may have a mixed error above 0.01, and the maximum mixed error must be at most 0.1.
Additional [stage checks](validation/README_en.md#stage-checks) cover quantization bytes, cross-rank Combine
transfers, Unpermute, and sentinels.

The test passes when the command exits with status `0` and ranks 0–7 all print `passed=True`.
Use `--tokens 1` for the single-token case, `--tokens 257` for the switch to Prefill, `--tokens 512` for
the start of the one-wave GMM2 lag, and `--pattern skewed` for skewed routing.

- The MegaMoE pytest files in [`tests/`](../../tests/) start with `test_mega_moe`.
  Device cases require `MEGAMOE_NPU_DEVICE` for single-card tests or `DEEPEP_MEGAMOE_NPU_DEVICES` for two-card tests.
  Pytest skips them when the relevant variable is unset.
- The [validation tools](validation/README_en.md) generate inputs, run the CPU reference, and check device results.
- Git ignores the default compilation cache under `artifacts/deepep_mega_moe/`.
  The command-line benchmark stores profiler data in a temporary directory and removes it after a successful run.

## EP8 Performance Test

On 2026-12-09, the catccos DSL and `ops-deepep` C++ implementations were benchmarked on a single node
with eight Ascend 950DT cards. The DSL snapshot included uncommitted changes on top of `ce5cdf5`.
Each card ran one rank using 32 AICs. The software stack was CANN 9.2.0, PyTorch 2.10.0, and torch_npu 2.10.0.post7.

| Text MoE configuration | Hidden dimension | Expert intermediate dimension | Total routed experts | Routed experts per card | Shared experts per card | Top-K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Pro | 7168 | 3072 | 384 | 48 | 1 | 6 |
| DeepSeek V4.1 Flash | 5120 | 2304 | 384 | 48 | 1 | 6 |

Both configurations used a SwiGLU clamp of 10. The two implementations used the same synthetic inputs and weights,
seed `20260922`, and deterministic balanced routing that cycled through ranks first.
Inputs were FP8 E4M3, routed expert weights were FP4 E2M1, shared expert weights were FP8 E4M3FN,
scales were E8M0, and outputs were BF16.
[DeepSeek V4 Pro configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) ·
[DeepSeek V4.1 Flash configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)

For each token count, both implementations ran 8 warmup launches after compilation, weight packing, and input copies.
Each NPU profiler capture began with 128 in-place `exp` operations on an `8192 × 8192` FP32 tensor to align
the device queues. The profiler then recorded 30 consecutive fused kernel launches. The last 15 rounds of each
capture were retained. Each round contributed the maximum kernel duration across the eight ranks.
The tables report p50 and p95 in µs over the 30 samples pooled from two captures.
The p50 reduction is `(1 − DSL p50 / C++ p50) × 100%`.

### DeepSeek V4 Pro

| Tokens per card | DSL p50 | C++ p50 | DSL p50 reduction | DSL p95 | C++ p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 111.768 | 146.501 | 23.71% | 113.324 | 150.096 |
| 32 | 603.551 | 621.635 | 2.91% | 606.520 | 626.298 |
| 64 | 620.423 | 634.009 | 2.14% | 624.398 | 636.146 |
| 128 | 645.534 | 653.454 | 1.21% | 648.445 | 657.998 |
| 256 | 687.099 | 702.000 | 2.12% | 692.451 | 703.868 |
| 257 | 761.708 | 823.028 | 7.45% | 763.896 | 825.072 |
| 512 | 807.344 | 858.725 | 5.98% | 844.632 | 890.538 |
| 1024 | 1232.441 | 1309.444 | 5.88% | 1270.168 | 1379.701 |
| 2048 | 2297.235 | 2368.106 | 2.99% | 2314.932 | 2376.692 |

### DeepSeek V4.1 Flash

| Tokens per card | DSL p50 | C++ p50 | DSL p50 reduction | DSL p95 | C++ p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 74.249 | 106.389 | 30.21% | 75.742 | 109.664 |
| 32 | 342.476 | 365.838 | 6.39% | 344.817 | 369.268 |
| 64 | 352.461 | 374.439 | 5.87% | 354.845 | 376.587 |
| 128 | 368.673 | 387.723 | 4.91% | 370.775 | 388.915 |
| 256 | 400.424 | 424.039 | 5.57% | 404.239 | 425.688 |
| 257 | 441.717 | 503.828 | 12.33% | 443.599 | 504.948 |
| 512 | 465.598 | 511.481 | 8.97% | 470.890 | 516.661 |
| 1024 | 681.442 | 748.782 | 8.99% | 692.846 | 775.106 |
| 2048 | 1270.019 | 1346.176 | 5.66% | 1271.998 | 1348.022 |

At 2048 tokens per card, the V4 Pro DSL results and the V4.1 Flash C++ results each use two valid replacement captures.
For each model configuration, all 72 per-rank BF16 outputs across the nine token counts matched the C++ outputs bit for bit.

A separate test at 32, 256, 257, and 1024 tokens per card routed the first half of the tokens to the same six experts
and the rest to randomly selected experts, then restored balanced routing. All 32 per-rank output pairs matched
bit for bit for each configuration. The CLI option `--pattern skewed` sends **all** tokens to the same experts.

The current [command-line benchmark](host/benchmark.py) records one capture per run.
Its `rank_max_mean_us` is a mean over the retained rounds in that capture. The tables above report percentiles
over two captures. To use the model dimensions from the tables, set `--hidden`, `--intermediate`, and `--tokens`
in the eight-card command and pass
`--experts-per-rank 48 --topk 6 --num-shared-experts 1 --block-num 32 --clamp-limit 10 --seed 20260922 --warmup 8 --iters 30 --pattern balanced`.
With 4096 tokens per card and the default `capacity`, increase `--heap-size` for both configurations.
