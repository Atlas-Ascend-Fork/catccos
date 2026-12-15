# MegaMoE validation tools

This package generates inputs, computes the CPU reference, and checks device results.
It also implements the command-line interface. The [host package](../host/) handles compilation,
symmetric workspace allocation, weight packing, and launch.

| File | Responsibility |
| --- | --- |
| [`runner.py`](runner.py) | Runs accuracy checks, smoke tests, benchmarks, offline TLA IR export, and offline compilation. The `__main__` block in `mega_moe.py` calls this entry point. |
| [`reference.py`](reference.py) | `make_inputs` generates inputs and weights using the DeepEP MegaMoE benchmark conventions. `reference_all` runs the complete CPU reference. |
| [`dispatch_reference.py`](dispatch_reference.py) | CPU reference for Pack, Route, Count/Prefix, Dispatch, GMM1, and SwiGLU |
| [`combine_reference.py`](combine_reference.py) | CPU reference for MX quantization, GMM2, Combine, and Unpermute |
| [`checks.py`](checks.py) | Compares device results with expected values prepared by `runner.py` and checks inputs, sentinels, and end-to-end accuracy |

## Stage checks

Before each validation launch, [`host.workspace.poison_sentinels`](../host/workspace.py) writes sentinels
to readiness counters and slots that clipping may leave unwritten. The checks can then detect any reliance
on stale values.

After each launch, the runner performs the following checks.

1. Compare Pack, Route, Count/Prefix, Dispatch, and GMM1 against the complete CPU reference.
   Recompute SwiGLU separately from the device's `gate_up` output.
2. When shared experts are enabled, recompute their outputs independently from the original planar
   FP8 weights and compare the results.
3. Use the device activations to compute reference values for quantization, GMM2, and Combine.
   Check MXFP8 data and scales byte for byte, then compare GMM2 outputs within tolerance.
4. Compare Combine outputs with the CPU reference within tolerance. Reconstruct the receive buffer
   from device GMM2 outputs and check it exactly. Clipped slots must remain zero and the last three
   rows must retain their sentinels.
5. Recompute Unpermute from the `expanded` buffer received on the device and the local shared expert
   results, if enabled. Check the output and its sentinels exactly.
6. Check the final output for all valid tokens using the DeepEP MegaMoE `golden.compare` mixed error rules.
   All values must be finite. At most 5% of elements may have a mixed error above 0.01,
   and no element may have a mixed error above 0.1.

The CPU reference decodes routed weights one expert at a time, skipping experts with no valid rows.
All projections decode E8M0 code `255` as NaN. The bitwise checks for Combine transfers and Unpermute
distinguish positive and negative zero. Multi-rank runs gather stage errors from all ranks before reporting them.

## Running the checks

From `python/tla_dist_dsl`, run `python -m examples.mega_moe.mega_moe --help` for the available options.
The [MegaMoE usage examples](../README_en.md#usage-examples) include single-card and eight-card commands.

- The default accuracy check enables `debug_intermediates=True` to write BF16 intermediate activations.
  In each iteration, every rank generates inputs for all ranks and computes the CPU reference.
- `--skip-golden` runs a smoke test with the production layout and generates only the local rank's inputs.
- `--iters N` with `N > 0` runs the [benchmark](../host/benchmark.py) and skips accuracy checks.

The dependency order is `validation` → `host` → kernel modules.
Importing the host or kernel modules does not load the validation package. Neither depends on `tests`.
