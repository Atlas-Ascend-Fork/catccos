# Host 编程与 SHMEM 初始化

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [English](../../en/dsl/host.md)

在 Host 侧，每个进程绑定一张设备。多卡样例用 `torch.distributed` 交换控制信息，用 SHMEM 管理对称内存，设备端通过 `tla_dist` 读写对端数据。按[构建指南](build.md)安装 `cann-shmem`，在导入前完成后端配置。

## 1. 初始化通信

| 场景 | 样例使用的初始化方式 | 需要共享的信息 |
| --- | --- | --- |
| 单机 MTE | `aclshmem_init_using_unique_id` | rank 0 广播的 UID |
| 单机 UDMA | `InitMode.UNIQUEID` | 同一 UID、引擎和 QP 数 |
| 双机 UDMA + RDMA | `InitMode.DEFAULT` | rank 0 的 TCP 地址、引擎和 QP 数 |

两种初始化模式任选一种。`rank` 为全局 rank，`rank_size` 为总卡数，`heap_bytes` 为每张卡的对称堆大小（字节）。使用网络队列时，各 rank 配置相同的 `qp_num`。

### UID 模式

1. 各进程选择本地设备。若配置 store TLS，检查配置接口的返回值为零。
2. rank 0 调用 `shmem.aclshmem_get_unique_id()`，通过 Host 控制组向所有 rank 广播返回的原始字节。
3. MTE 路径直接调用 `shmem.aclshmem_init_using_unique_id(rank, rank_size, heap_bytes, uid)`。UDMA 或 RDMA 路径使用下面的属性初始化流程。
4. 逐次检查状态码，所有 rank 均初始化成功后再分配对称张量。

以下片段以单机 UDMA 为例。UDMA 的 QP 接口要求 `ACLSHMEM_RELAY_SUPPORT=OFF`。使用 RDMA 时将引擎设为 `shmem.OpEngineType.ROCE`。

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

### DEFAULT 模式

以下片段适用于每台机器有多张卡的双机场景。所有 rank 使用同一 `ip_port`。地址格式为 `tcp://<rank0-ip>:<port>`，端口须与 torchrun 的 `MASTER_PORT` 不同。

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

[样例初始化代码](../../../python/tla_dist_dsl/examples/common/shmem_utils.py) 还会检查地址长度，并在启动 kernel 前核对每个同机对端的 UDMA QP0 路由。

## 2. 分配对称张量

各 rank 按相同顺序分配相同形状和类型的张量。要让其他 rank 通过 PUT 写入张量，请先分配对称目的缓冲区。

```python
output = shmem.aclshmem_create_tensor(shape, dtype, device_id)
```

## 3. 编译与启动

### `compile`

用样本参数特化含通信操作的 kernel。纯计算 kernel 使用 `tla.compile`。

```text
compile(func: Any, *args: Any, **kwargs: Any) -> JitCompiledFunction
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `func` | `Any` | 经 `@tla.kernel` 装饰的入口函数。特化后须包含 `tla_dist` 通信操作。 |
| `*args` | `Any` | 按形参顺序提供的编译样本。张量可用 `tla.make_fake_tensor` 描述形状、布局和类型。 |
| `**kwargs` | `Any` | 以关键字传入的样本参数和编译选项。 |

返回可调用的 `JitCompiledFunction`。启动时传入已绑定实际设备内存的张量，用 `block_num` 指定启动的 AIC 数。图捕获时，将流上的 barrier 排在 kernel 前面，二者使用同一条 ACL stream。

```python
artifact = tla_dist.compile(kernel, *samples)
artifact(*launch_args, block_num=aic_count)
```

## 4. 释放资源

所有 rank 的设备任务完成后，各 rank 按一致的顺序调用 `aclshmem_free_tensor` 释放原始张量。检查 `aclshmem_finalize` 的返回值后，再销毁 Host 进程组。

## Host 侧 SHMEM API

下表中的接口均从 `import shmem` 导入的模块调用。可查阅 [SHMEM Python 接口说明](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/docs/zh/api/pythonAPI.md) 和[样例源码](../../../python/tla_dist_dsl/examples/common/shmem_utils.py)。

| 接口 | 用途 | 返回值 |
| --- | --- | --- |
| `set_conf_store_tls(enabled, tls_info)` | 初始化前配置 store TLS。 | `int` 状态码 |
| `aclshmem_get_unique_id()` | 在 rank 0 生成 UID。 | `bytes` |
| `aclshmem_init_using_unique_id(rank, rank_size, heap_bytes, uid)` | 使用广播的 UID 初始化 MTE 通信。 | `int` 状态码 |
| `aclshmemx_set_attr_uniqueid_args(rank, rank_size, heap_bytes, uid, attr)` | 将 `UniqueId` 和进程信息写入 `InitAttr`。 | `int` 状态码 |
| `aclshmemx_set_qp_num(engine, qp_num)` | 初始化前设置指定引擎的队列数。 | `int` 状态码 |
| `aclshmemx_init_attr(mode, attr)` | 按 `InitMode` 和 `InitAttr` 建立通信。 | `int` 状态码 |
| `aclshmem_create_tensor(shape, dtype, device_id)` | 在对称内存上创建张量。 | `torch.Tensor` |
| `aclshmem_barrier_all()` | 等待全部 PE 到达 Host 同步点。 | `None` |
| `aclshmemx_barrier_all_on_stream(int(stream.npu_stream))` | 将全 PE 屏障排入指定 ACL stream。 | `None` |
| `aclshmem_free_tensor(tensor)` | 集体释放对称张量。 | `None` |
| `aclshmem_finalize()` | 释放 SHMEM 运行时资源。 | `int` 状态码 |

状态码为 0 表示成功。流上屏障入队后，还需等待流执行到相应位置。
