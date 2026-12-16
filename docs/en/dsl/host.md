# Host programming and SHMEM initialization

[DSL home](../../../python/tla_dist_dsl/README_en.md) · [API index](api.md) · [简体中文](../../zh/dsl/host.md)

Bind each process to a local device. Multi-device examples exchange control data through `torch.distributed`, allocate symmetric memory with SHMEM and access peers through `tla_dist` on the device. Follow the [build guide](build.md) to install `cann-shmem` and configure the backend before importing the packages.

## 1. Initialize communication

| Scenario | Initialization used in the example | Information shared by all ranks |
| --- | --- | --- |
| Single-node MTE | `aclshmem_init_using_unique_id` | UID broadcast by rank 0 |
| Single-node UDMA | `InitMode.UNIQUEID` | Common UID, engine and QP count |
| Two-node UDMA + RDMA | `InitMode.DEFAULT` | TCP endpoint on rank 0, engines and QP counts |

Choose one initialization mode. Use the global `rank`, the total `rank_size` and the per-device symmetric heap size `heap_bytes` in bytes. Configure the same `qp_num` on each rank when using network queues.

### UID mode

1. Select the local device in each process. If configuring store TLS, verify that the call returns zero.
2. On rank 0, call `shmem.aclshmem_get_unique_id()` and broadcast the returned bytes through the host control group.
3. For MTE, call `shmem.aclshmem_init_using_unique_id(rank, rank_size, heap_bytes, uid)` directly. For UDMA or RDMA, initialize the attributes as shown below.
4. Check each status code and wait for successful initialization on all ranks before allocating symmetric tensors.

The following fragment uses single-node UDMA. UDMA QP APIs require `ACLSHMEM_RELAY_SUPPORT=OFF`. For RDMA, select `shmem.OpEngineType.ROCE`.

```python
import shmem

attr = shmem.InitAttr()
native_uid = shmem.UniqueId.from_bytes(bytes(uid))
status = shmem.aclshmemx_set_attr_uniqueid_args(rank, rank_size, heap_bytes, native_uid, attr)
if status != 0:
    raise RuntimeError(f"Setting UID failed: {status}")
engine = shmem.OpEngineType.UDMA
status = shmem.aclshmemx_set_qp_num(engine, qp_num)
if status != 0:
    raise RuntimeError(f"Setting QP count failed: {status}")
attr.option_attr.data_op_engine_type = engine
if engine == shmem.OpEngineType.UDMA:
    attr.runtime_config.udma_shared_jetty = shmem.ConfigState.DISABLED
status = shmem.aclshmemx_init_attr(shmem.InitMode.UNIQUEID, attr)
if status != 0:
    raise RuntimeError(f"SHMEM initialization failed: {status}")
```

### DEFAULT mode

The following fragment targets two nodes with multiple devices each. Supply the same `ip_port` on every rank. Use `tcp://<rank0-ip>:<port>` with a port distinct from torchrun's `MASTER_PORT`.

```python
import shmem

attr = shmem.InitAttr()
attr.my_rank, attr.n_ranks = rank, rank_size
attr.local_mem_size, attr.ip_port = heap_bytes, ip_port
attr.option_attr.sockFd = -1
engines = shmem.OpEngineType
for engine in (engines.UDMA, engines.ROCE):
    status = shmem.aclshmemx_set_qp_num(engine, qp_num)
    if status != 0:
        raise RuntimeError(f"Setting QP count for {engine} failed: {status}")
attr.option_attr.data_op_engine_type = engines(int(engines.UDMA) | int(engines.ROCE))
attr.runtime_config.udma_shared_jetty = shmem.ConfigState.DISABLED
status = shmem.aclshmemx_init_attr(shmem.InitMode.DEFAULT, attr)
if status != 0:
    raise RuntimeError(f"SHMEM initialization failed: {status}")
```

The [initialization helper](../../../python/tla_dist_dsl/examples/common/shmem_utils.py) also checks the endpoint length and validates the UDMA QP0 route to each local peer before launch.

## 2. Allocate symmetric tensors

Allocate the same shapes and dtypes in the same order on every rank. Allocate a symmetric destination before another rank issues a PUT to it.

```python
output = shmem.aclshmem_create_tensor(shape, dtype, device_id)
```

## 3. Compile and launch

### `compile`

Specialize a kernel containing communication operations using sample arguments. Use `tla.compile` for pure compute kernels.

```text
compile(func: Any, *args: Any, **kwargs: Any) -> JitCompiledFunction
```

| Parameter | Type | Description |
| --- | --- | --- |
| `func` | `Any` | A `@tla.kernel` entry whose specialized IR contains a `tla_dist` operation. |
| `*args` | `Any` | Positional compile samples. Use `tla.make_fake_tensor` to describe tensor shape, layout and dtype. |
| `**kwargs` | `Any` | Keyword samples and compiler options. |

The result is a callable `JitCompiledFunction`. Bind actual device memory to the tensor arguments at launch and pass the AIC count in `block_num`. For graph capture, enqueue the barrier before the kernel on the same ACL stream.

```python
artifact = tla_dist.compile(kernel, *samples)
artifact(*launch_args, block_num=aic_count)
```

## 4. Release resources

After device work finishes on every rank, call `aclshmem_free_tensor` on the original tensors in a consistent order across ranks. Check the return value of `aclshmem_finalize` before destroying the host process group.

## Host-side SHMEM API

Call these functions through the module loaded by `import shmem`. See the [SHMEM Python API guide](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/docs/en/api/pythonAPI.md) and [example initialization code](../../../python/tla_dist_dsl/examples/common/shmem_utils.py).

| API | Purpose | Result |
| --- | --- | --- |
| `set_conf_store_tls(enabled, tls_info)` | Configure store TLS before initialization. | `int` status |
| `aclshmem_get_unique_id()` | Generate the UID on rank 0. | `bytes` |
| `aclshmem_init_using_unique_id(rank, rank_size, heap_bytes, uid)` | Initialize MTE communication with the broadcast UID. | `int` status |
| `aclshmemx_set_attr_uniqueid_args(rank, rank_size, heap_bytes, uid, attr)` | Set the UID and rank information in `InitAttr`. | `int` status |
| `aclshmemx_set_qp_num(engine, qp_num)` | Set the engine’s queue count before initialization. | `int` status |
| `aclshmemx_init_attr(mode, attr)` | Initialize communication using `InitMode` and `InitAttr`. | `int` status |
| `aclshmem_create_tensor(shape, dtype, device_id)` | Allocate a symmetric tensor. | `torch.Tensor` |
| `aclshmem_barrier_all()` | Wait for every PE to reach a host barrier. | `None` |
| `aclshmemx_barrier_all_on_stream(int(stream.npu_stream))` | Enqueue a world barrier on the specified ACL stream. | `None` |
| `aclshmem_free_tensor(tensor)` | Collectively free a symmetric tensor. | `None` |
| `aclshmem_finalize()` | Release SHMEM runtime resources. | `int` status |

A zero status indicates success. A stream barrier takes effect when the stream executes it.
