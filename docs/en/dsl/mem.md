# mem - Symmetric address translation

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [`mem.py`](../../../python/tla_dist_dsl/catccos/tla_dist/mem.py) · [简体中文](../../zh/dsl/mem.md)

Obtain a directly accessible peer pointer in the AIV scalar body or SIMT.

Every signature accepts the keyword-only argument `loc` of type `mlir_ir.Location | None`. It defaults to `None`. Omit it unless you need to supply a source location for MLIR.

## `shmem_ptr`

Translate a symmetric GM pointer to the corresponding address on a PE.

```text
shmem_ptr(ptr: Pointer, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> Pointer
```

| Parameter | Type | Description |
| --- | --- | --- |
| `ptr` | `Pointer` | Local GM pointer into a symmetric allocation. An offset address must meet the alignment of the intended access. |
| `pe` | `IndexLike` | Peer rank in WORLD in the range `[0, n_pes())`. |

**Returns** `Pointer` with the input element type and declared byte alignment.

The PE must have a direct mapping. Translation alone transfers no data. Coordinate accesses separately. [RMA functions](rma.md) translate addresses using `pe`, so pass them the local symmetric view. Here `dst` is a 4-byte-aligned symmetric Int32 pointer.

```python
remote = tla_dist.shmem_ptr(dst, peer)
tla.arch.store_bypass_dcache(remote, value)
```

See the [pointer translation test](../../../python/tla_dist_dsl/tests/end_to_end/test_shmem_ptr.py).
