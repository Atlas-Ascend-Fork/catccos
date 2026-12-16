# mem - 对称内存地址转换

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [API 速查](api.md) · [`mem.py`](../../../python/tla_dist_dsl/catccos/tla_dist/mem.py) · [English](../../en/dsl/mem.md)

在 AIV 标量区或 SIMT 内获取一个可直接访问的对端指针。

签名中的 `loc` 是仅限关键字的可选参数，类型为 `mlir_ir.Location | None`，默认值为 `None`。它记录 MLIR 源位置，普通调用可省略。

## `shmem_ptr`

将本地对称 GM 指针转换为指定 PE 的对应地址。

```text
shmem_ptr(ptr: Pointer, pe: IndexLike, *, loc: mlir_ir.Location | None = None) -> Pointer
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `ptr` | `Pointer` | 本地对称分配内的 GM 指针。传入视图内偏移后的地址时，需满足实际访问的对齐要求。 |
| `pe` | `IndexLike` | 对端的 WORLD rank，取值为 `[0, n_pes())`。 |

**返回值**　`Pointer`，保留输入指针的元素类型和声明的字节对齐。

要求该 PE 有直连映射。地址转换本身不搬运数据，读写前后的同步由调用方安排。[RMA 接口](rma.md)自行按 `pe` 转换地址，向它们传本地对称视图即可。下例中 `dst` 是 4 B 对齐的对称 Int32 指针。

```python
remote = tla_dist.shmem_ptr(dst, peer)
tla.arch.store_bypass_dcache(remote, value)
```

参见[地址转换测试](../../../python/tla_dist_dsl/tests/end_to_end/test_shmem_ptr.py)。
