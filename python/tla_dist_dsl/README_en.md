# CATCCOS TLA Dist DSL

[简体中文](README.md)

Use `catlass.tla` for computation and `catccos.tla_dist` for cross-rank communication on Ascend 950PR and 950DT. The host initializes communication and manages symmetric memory with the SHMEM Python API.

## Developer guides

| Task | Guide |
| --- | --- |
| Install dependencies, build the DSL and verify results on two devices | [Build from source](../../docs/en/dsl/build.md) · [Quick start](../../docs/en/dsl/quickstart.md) |
| Choose a communication primitive | [API index by module](../../docs/en/dsl/api.md) · [Synchronization and signals](../../docs/en/dsl/synchronization.md) |
| Initialize SHMEM, allocate tensors and launch a kernel | [Host programming](../../docs/en/dsl/host.md) |
| Test transfers, signals and collectives | [Multi-device end-to-end tests](tests/end_to_end/README.md) |

## Python DSL API

[Browse the API tables by module](../../docs/en/dsl/api.md) or go directly to signatures, parameters and examples.

| Module | Purpose |
| --- | --- |
| [`amo`](../../docs/en/dsl/amo.md) | FP32 accumulation and Int32 signal updates |
| [`collective`](../../docs/en/dsl/collective.md) | Synchronization within a team or WORLD |
| [`direct`](../../docs/en/dsl/direct.md) | PE queries, queue completion and signals |
| [`mem`](../../docs/en/dsl/mem.md) | Peer pointers into symmetric memory |
| [`rma`](../../docs/en/dsl/rma.md) | One-sided access, tile copies and cooperative SIMT transfers |

## Fusion examples

| Example | What it demonstrates |
| --- | --- |
| [Matmul-ReduceScatter](examples/fusion_ops/matmul_reduce_scatter.py) | Sum the matrix products across ranks and partition the result by row. |
| [QuantMatmul-AllToAll](../../docs/en/dsl/quant_matmul_alltoall.md) | Distribute BF16 results by column and measure effective bandwidth with single-node MTE or UDMA, or two-node UDMA + RDMA. |
| [AllToAll-Matmul](../../docs/en/dsl/alltoall_matmul.md) | Exchange row windows of A and multiply each shard by the corresponding rows of local B. Supports BF16 and MXFP8 inputs. |
| [MegaMoE](examples/mega_moe/README_en.md) | Verify decode and prefill with A8W4 routed experts and optional rank-local A8W8 shared experts. |
