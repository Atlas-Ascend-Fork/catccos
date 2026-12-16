# QuantMatmul-AllToAll

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [样例源码](../../../python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py) · [English](../../en/dsl/quant_matmul_alltoall.md)

每个 rank 计算本地矩阵积 `A @ B`，再沿 N 轴按目标 rank 分片。设全局 rank 数为 P，每个 rank 收到 P 个 `M × (N/P)` 的 BF16 分片，按来源 rank 顺序拼成 `(P × M, N/P)`。量化 scale 仅参与本地计算。

以两卡为例，A₀、A₁ 是两卡的输入，B₀、B₁ 是同一权重矩阵的左右两半。

| 输出行 | rank 0 的输出 | rank 1 的输出 |
| --- | --- | --- |
| `[0, M)` | A₀ × B₀，本卡写入 | A₀ × B₁，来自 rank 0 |
| `[M, 2M)` | A₁ × B₀，来自 rank 1 | A₁ × B₁，本卡写入 |

## 运行条件

完成[源码构建](build.md)后，在 `python/tla_dist_dsl` 下执行本页命令。按每个进程一张卡分配可见设备。多机时每台机器的卡数相同，rank 按节点连续编号。

| 参数 | 说明 |
| --- | --- |
| `--format` | 默认 `mxfp8`（E4M3），也可选 `mxfp4`（E2M1）或 `bf16`。 |
| `--m`、`--n`、`--k` | 均为正整数。P 为 2 至 32，N 必须能被 `128 × P` 整除，K 为 128 的整数倍。M 支持尾块。 |
| `--group-size` | 单机省略或设为 0 时使用 MTE。指定正数时须等于每台机器的进程数。多机默认使用 `LOCAL_WORLD_SIZE`。 |
| `--comm-interval` | 每轮的 M 方向 tile 数上限，每个 tile 覆盖 128 行。省略时自适应，显式取值为 1 至 64。 |
| `--shmem-port` | 双机默认使用 8788。端口须可达、空闲且不同于 `MASTER_PORT`。 |

## 单机双卡验证

先用 `--dump-tlair` 检查 IR。`--rank-size` 仅用于离线生成 IR，上卡时由 torchrun 提供总卡数。

```bash
python examples/fusion_ops/quant_matmul_alltoall.py --dump-tlair --rank-size 2
```

以下两条命令依次验证 MTE 和 UDMA。单机默认通过 UID 初始化 SHMEM，显式传入 `--shmem-port` 时使用 DEFAULT 模式。保留脚本名后的 `--`，将样例参数与 torchrun 参数分开。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 --force-recompile

python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 --group-size 2
```

默认 `M=385`、`N=1024`、`K=256`，两个 rank 的输出形状均为 `(770, 512)`。

## 双机 32 卡验证

每台机器使用 16 张卡，同机对端走 UDMA，跨机对端走 RDMA。在两端按[构建指南](build.md)检查 SHMEM 选择的 RDMA 后端，确保 UDMA relay 关闭。

1. 两端将 `MASTER_ADDR` 设为节点 0 的可达 IP。节点 0 设置 `export NODE_RANK=0`，节点 1 设置 `export NODE_RANK=1`。
2. 在两端的 Bash 终端中定义下列函数并运行同一组参数。torchrun 使用 `MASTER_PORT`，SHMEM 用 [DEFAULT 模式](host.md)连接 `tcp://<MASTER_ADDR>:8788`。

```bash
run_qmma_32() {
  python -m torch.distributed.run --nnodes=2 --nproc-per-node=16 \
    --node-rank="${NODE_RANK:?set 0 or 1}" --master-addr="${MASTER_ADDR:?set node 0 IP}" \
    --master-port="${MASTER_PORT:-29500}" \
    examples/fusion_ops/quant_matmul_alltoall.py -- \
    --group-size 16 --shmem-port 8788 --format mxfp8 "$@"
}

run_qmma_32 --m 769 --n 8192 --k 256 --force-recompile
```

**通过条件**为 32 个 rank 均打印 `output=(24608, 256) passed=True`，两端的启动命令均正常退出。样例收集各 rank 解码后的输入，在 CPU 上计算本卡应收到的分片，按 BF16 舍入后使用 `torch.allclose` 比较，`rtol=1/64`、`atol=1/16`。

## 带宽测试

下列两种规模均测试每个对端 1 MiB 的 BF16 结果。双机测试复用上面的 Bash 函数，两端都要执行。

**单机双卡**

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  examples/fusion_ops/quant_matmul_alltoall.py -- --format mxfp8 \
  --m 512 --n 2048 --k 256 --benchmark --warmup 5 --iterations 50
```

**双机 32 卡**

```bash
run_qmma_32 --m 1024 --n 16384 --k 256 --benchmark --warmup 5 --iterations 50
```

更换档位时只改 M 和 N，保持 `K=256`。表中每个分片均为 256 列的整数倍，与 C++ 样例的 MX 配置对齐。DSL 也支持每个分片末尾剩余 128 列。

| 每个对端的数据量 | 双卡 M | 双卡 N | 32 卡 M | 32 卡 N |
| --- | ---: | ---: | ---: | ---: |
| 4 KiB | 8 | 512 | 8 | 8192 |
| 64 KiB | 128 | 512 | 128 | 8192 |
| 1 MiB | 512 | 2048 | 1024 | 16384 |
| 4 MiB | 1024 | 4096 | 2048 | 32768 |
| 8 MiB | 2048 | 4096 | 4096 | 32768 |

所有 rank 校验通过后，rank 0 打印一行 `benchmark`。每次迭代取所有 rank 中最大的 NPU Event 耗时，舍弃预热后计算均值 `fused_mean_us` 和第 95 百分位 `fused_p95_us`。

计时包含矩阵计算、数据搬运和设备侧同步。编译、每次启动前的会合、双机读回前的 Gloo 同步和 CPU 校验不计时。短 kernel 的计时可能包含 Host 下发间隙。

| 字段 | 计算方式 | 32 卡、每个对端 1 MiB |
| --- | --- | --- |
| `peer_bytes` | `M × (N/P) × 2` | 1,048,576 B |
| `remote_bytes_per_rank` | `peer_bytes × (P - 1)` | 32,505,856 B |
| `effective_GBps_per_rank` | `remote_bytes_per_rank / (fused_mean_us × 1000)` | 按单卡向 31 个对端发送的总字节数计算，单位为十进制 GB/s。 |

该带宽反映整个融合算子的有效吞吐量。统计时排除本卡分片和接收字节数。

## 分轮通信与同步

[计算与通信 kernel](../../../python/tla_dist_dsl/examples/common/dgemm/kernel/quant_matmul_alltoall.py) 将本卡分片直接写入输出，其余分片写入两个交替使用的发送槽。发送槽按 `[槽位, 目标 rank, 行, 分片列]` 排布。

```mermaid
flowchart TD
    A["AIC 计算本轮矩阵分块"] --> B["本卡分片直接写输出"]
    A --> C["远端分片写入发送槽 0 或 1"]
    C --> D["单机 MTE 路径<br/>配对 AIV 按 tile 搬运"]
    C --> E["分层路径<br/>AIV 按对端等待计数并提交 PUT"]
    D --> F["MTE 写回后释放槽位<br/>最后执行 barrier_all"]
    E --> G["复用前 quiet<br/>本卡 AIV 会合后释放槽位"]
    G -.-> A
    E --> H["全部轮次结束<br/>发送 Ready 并等齐各来源"]
```

每轮最多处理 `128 × commInterval` 行，默认 `commInterval = min(32, max(1, ceil(M/256)))`。双机示例的 M 为 769，默认分两轮处理 512 行和 257 行。指定 `--comm-interval 2` 时分为 256、256、256、1 行，第 3 轮首次复用槽 0。

**分层通信的同步机制**

1. **生产数据**。复用发送槽前，AIC 等待释放信号。每个 AIC 通过 FIX 写完本轮负责的某个对端的最后一块后，给本卡该槽位、该对端的计数器加一。
2. **按对端发送**。优先调度跨组对端。每个对端的 QP0 由一个 AIV 负责。该对端参与计算的 AIC 全部写完后，AIV 就可以提交连续窗口的 PUT，无需等其他对端。超出[单次请求上限](rma.md)时底层拆分。
3. **释放发送槽**。复用发送槽前，各 AIV 对负责的对端执行 `quiet`。本卡 AIV 通过 `all_sent` 会合后通知 AIC，允许写入下一轮数据。
4. **确认接收**。全部轮次结束后，RDMA 在同一条有序 QP0 上依次发送数据和 Ready。UDMA 先 `quiet` 等待尾部数据完成，再发送 Ready。两条路径都等待 Ready 的 PUT 完成。本卡 AIV 0 检查每个远端来源的标志是否达到本次启动的 `epoch`。详见 [notify_peer 和 wait_all](../../../python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py)。

## 计算分块

与 Matmul-ReduceScatter 共用 [TilingParams](../../../python/tla_dist_dsl/examples/common/params.py)，通过 `use_mx` 和 `group_size` 选择计算和通信路径。每个 L1 K 块分成多个 L0 K 切片，量化格式同时读取对应的 scale。每个输出块只在第一个 K 切片初始化累加器。

| 输入格式 | L1 分块（M × N × K） | L0 分块（M × N × K） |
| --- | --- | --- |
| MXFP8 | 128 × 256 × 256 | 128 × 256 × 128 |
| MXFP4 | 128 × 256 × 512 | 128 × 256 × 128 |
| BF16 | 128 × 256 × 256 | 128 × 256 × 64 |
