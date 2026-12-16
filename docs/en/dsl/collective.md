# collective - Collective synchronization

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [`collective.py`](../../../python/tla_dist_dsl/catccos/tla_dist/collective.py) · [简体中文](../../zh/dsl/collective.md)

Call collectives in the AIV scalar body. All members of the team must call them in the same order, with all participating AIVs on each device reaching each call. WORLD contains all PEs in the SHMEM instance.

Every signature accepts the keyword-only argument `loc` of type `mlir_ir.Location | None`. It defaults to `None`. Omit it unless you need to supply a source location for MLIR.

Explicit RDMA collectives require [an RDMA backend selected by SHMEM](build.md). On this explicit path, a rank passing `ACLSHMEM_TEAM_INVALID` (`-1`) skips the team operation. Participants should use a valid team handle. Keep SHMEM's RDMA synchronization scratch and events separate from active kernel resources. See the [collective and signal test](../../../python/tla_dist_dsl/tests/end_to_end/test_sync_signal.py).

## `sync`

Wait for members of the selected team to reach the synchronization point.

```text
sync(
    transport: str | IndexLike = "auto",
    team: IndexLike | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `transport` | `str \| IndexLike` | One of `"auto"`, `"mte"`, `"rdma"`. Defaults to `"auto"`. |
| `team` | `IndexLike \| None` | SHMEM team handle. `None` (default) selects WORLD. |

`"auto"` selects direct MTE or an MTE/RDMA signal exchange according to reachability. `"mte"` requires direct mappings between participants. `"rdma"` exchanges signals over RDMA. [Complete pending copies](synchronization.md) before consuming the data.

`sync(team)` is shorthand for `sync("auto", team)`. A single integer argument denotes a team handle.

```python
tla_dist.sync("mte", team)
```

## `sync_all`

Wait for all PEs in WORLD to reach the synchronization point.

```text
sync_all(transport: str = "auto", *, loc: mlir_ir.Location | None = None) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `transport` | `str` | One of `"auto"`, `"mte"`, `"rdma"`. Defaults to `"auto"`. |

`"auto"` selects direct MTE or an MTE/RDMA signal exchange according to reachability. `"mte"` requires direct mappings between participants. `"rdma"` exchanges signals over RDMA. [Complete pending copies](synchronization.md) before consuming the data.

```python
tla_dist.sync_all("mte")
```

## `barrier`

Wait for completion on the selected backend, then synchronize members of the selected team.

```text
barrier(
    transport: str | IndexLike = "auto",
    team: IndexLike | None = None,
    *,
    loc: mlir_ir.Location | None = None,
) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `transport` | `str \| IndexLike` | One of `"auto"`, `"rdma"`. Defaults to `"auto"`. |
| `team` | `IndexLike \| None` | SHMEM team handle. `None` (default) selects WORLD. |

With `"auto"`, local AIVs synchronize, AIV 0 calls SHMEM quiet and the group rendezvous follows the topology. Automatic completion covers QP0 for RDMA and direct UDMA. `"rdma"` waits for all RDMA QPs to the other members before exchanging signals.

The issuer must [complete](direct.md#quiet) any remaining active queues before the rendezvous.

`barrier(team)` is shorthand for `barrier("auto", team)`. A single integer argument denotes a team handle.

```python
tla_dist.barrier(team=team)
```

## `barrier_all`

Wait for completion on the selected backend, then synchronize all PEs in WORLD.

```text
barrier_all(transport: str = "auto", *, loc: mlir_ir.Location | None = None) -> None
```

| Parameter | Type | Description |
| --- | --- | --- |
| `transport` | `str` | One of `"auto"`, `"rdma"`. Defaults to `"auto"`. |

With `"auto"`, local AIVs synchronize, AIV 0 calls SHMEM quiet and the group rendezvous follows the topology. Automatic completion covers QP0 for RDMA and direct UDMA. `"rdma"` waits for all RDMA QPs to the other members before exchanging signals.

The issuer must [complete](direct.md#quiet) any remaining active queues before the rendezvous.

```python
tla_dist.barrier_all()
```
