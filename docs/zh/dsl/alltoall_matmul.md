# Ascend 950 AllToAll-Matmul 融合算子

[DSL 首页](../../../python/tla_dist_dsl/README.md) · [样例源码](../../../python/tla_dist_dsl/examples/fusion_ops/alltoall_matmul.py) · [English](../../en/dsl/alltoall_matmul.md)

## 算子功能

AllToAll-Matmul 基于 TLA Dist DSL，在单个 MIX Kernel 中融合 AllToAll 通信与矩阵乘法。各 rank 按行窗口交换矩阵 A 的分片。在接收后续分片的同时，每个 rank 将当前分片与本地权重矩阵 B 中对应的行块相乘。算子支持 BF16 和 MXFP8 两种输入模式，沿 K 维以 FP32 累加各分片的乘积，最终输出 BF16 矩阵 C。

## 输入与输出

设参与通信的 rank 数为 `P`，每个 rank 的输出形状为 `[M, N]`。`K` 为所有来源分片拼接后的总宽度，单个来源的分片宽度为 `L = K / P`。

| 张量 | 每个 rank 的逻辑形状 | 数据类型 | 存储布局 |
| --- | --- | --- | --- |
| 输入 A | `[P × M, L]` | BF16 或 MXFP8 | 行主序 |
| 权重 B | `[K, N]` | 与 A 相同 | 列主序 |
| 输出 C | `[M, N]` | BF16 | 行主序 |

源 rank `s` 将 A 按行等分为 `P` 个分片，第 `d` 个分片供目标 rank `d` 使用。目标 rank 将该分片与本地 B 中从第 `s × L` 行开始的连续 `L` 行相乘。下式中，下标从 0 开始，`@` 表示矩阵乘法。MXFP8 模式下，A 和 B 表示应用缩放因子后的数值。

```text
C_d = BF16(Σ_{s=0}^{P-1} A_s[d*M : (d+1)*M, :] @ B_d[s*L : (s+1)*L, :])
```

### 参数约束

- `P` 支持 2、4、8、16、32。`M`、`N`、`K` 均为正整数，`N` 须为 16 的倍数，`K` 须能被 `P` 整除。
- 窗口行数 `--window-rows` 默认为 512，须为 256 的正整数倍。接收槽数 `--ring-slots` 默认为 4，至少为 2。
- BF16 模式下，`L` 可为任意正整数。A 分片和 B 的对应分段均按实际宽度 `L` 存储。
- MXFP8 模式下，`L` 须为 64 的倍数。A 和 B 使用 E4M3 编码，沿 K 维每 32 个元素共享一个 E8M0 缩放因子。A 的缩放因子随分片发送，B 及其缩放因子保留在本地。
- A 的行数以及 B、C、环形接收缓冲区各自的元素总数均须小于 `2^31`。

## 实现原理

### 分窗通信

算子沿 M 维将各分片划分为行窗口。每个接收槽为 `P - 1` 个远端来源分别预留一个窗口的空间。本卡分片由计算核（AIC）直接从本地 A 读取。

编号为 `0` 至 `P - 1` 的向量核（AIV）按目标 rank 分工，跳过本卡，因此实际有 `P - 1` 个 AIV 发送数据。编号为 `P` 的 AIV 负责协调本卡接收槽的释放。每卡启动 MIX Kernel 时至少需要 `P + 1` 个可用 AIV，当前实现最多支持 128 个 AIC。

单机默认使用 UDMA，也可通过 `--group-size 0` 选择 MTE。多机运行时，节点内使用 UDMA，节点间使用 RDMA。

### 分块计算

AIC 按输出块分工。对每个输出块，AIC 先计算本卡分片的部分积，再按源 rank 编号从小到大依次处理远端分片。各分片的部分积在 L0C 中以 FP32 累加，完成全部 K 分段后转换为 BF16 并写回一次。

#### L1/L0 分块配置

下表按 M × N × K 列出各级分块配置。BF16 模式下，AIC 按各分片的剩余宽度读取并计算 K 维尾块。MXFP8 模式下，L1 的 K 分块取 256、128、64 中能整除 `L` 的最大值，L0 的 K 分块上限为 128。

| 输入类型 | 分片宽度条件 | L1 分块 | L0 分块 |
| --- | --- | --- | --- |
| BF16 | 任意正整数 `L` | 256 × 256 × 128 | 256 × 256 × 64 |
| MXFP8 | `L` 是 256 的倍数 | 256 × 256 × 256 | 256 × 256 × 128 |
| MXFP8 | `L` 是 128 的倍数且不是 256 的倍数 | 256 × 256 × 128 | 256 × 256 × 128 |
| MXFP8 | `L` 是 64 的倍数且不是 128 的倍数 | 256 × 256 × 64 | 256 × 256 × 64 |

A 和 B 均使用三级 L1 缓冲和两级 L0 缓冲，各自维护搬运事件。AIC 可在等待远端 A 的同时预取本地 B，并在计算当前 K 块时加载下一块。MXFP8 模式下，可一次加载连续多个 K 块所需的缩放因子，各块按偏移读取对应的因子。

普通窗口的输出块按全局块序号轮转分配给各 AIC。当 N 能被列块宽度 256 整除时，AIC 在进入窗口循环前以 16 行为单位评估尾窗分块方案。在不增加单核最大矩阵乘调用次数的前提下，选择各核累计工作量峰值最低的方案。

### 窗口同步与槽位复用

每个窗口使用 `ticket` 标识，从 1 开始，按窗口顺序跨轮递增。若本轮最后一个 `ticket` 将超过 `2^32 - 1`，Host 会在本轮开始前清空控制区，从 1 重新计数。设接收槽数为 `S`，收发双方按 `(ticket - 1) % S` 确定接收槽号。

| 同步信号 | 更新方 | 更新条件与含义 |
| --- | --- | --- |
| `Ready[s]` | 源 rank 的发送 AIV | 将目标卡的 `Ready[s]` 更新为当前窗口的 `ticket`，确保目标卡读到该值时，本窗数据及所需的缩放因子均已可见。 |
| `Done[i]` | 目标卡的 AIC `i` | MTE2 读完本窗输入后，将 `Done[i]` 更新为当前窗口的 `ticket`。未分配到输出块的 AIC 直接更新。 |
| `Frontier` | 目标卡的协调 AIV | 所有远端来源均满足 `Ready[s] >= Frontier + 1` 时，将 `Frontier` 加 1。 |
| `Free` | 目标卡的协调 AIV | 取 `Frontier` 与所有 AIC 的 `Done` 的最小值，表示已释放窗口的最大 `ticket`。 |

发送方通过以下方式保证目标卡看到 `Ready` 时，本窗数据已经可读。

- **UDMA** 在目标 rank 的 QP0 上[合并提交](rma.md#submitstate)每个窗口的写入。发送 A 和可选的缩放因子时使用 `DEFER + RO`，写入 `Ready` 时使用 `SUBMIT + SO`。[SO 顺序保证](rma.md#udmaopconfig)使此前的数据写入先于 `Ready` 完成。发送方在提交后调用一次 `quiet`，再复用本地 `Ready` 暂存区。
- **RDMA** 先用 MTE 将分片和可选的缩放因子搬到本地发送槽（TX），再通过同一条 RDMA QP0 依次写入数据和 `Ready`。复用本地发送槽前，发送方会确认上一次传输已完成。
- **MTE** 直接将分片和可选的缩放因子写入对端接收槽，确认对端可见后再写入 `Ready`。

读取分片和复用接收槽分别由 `Ready` 和 `Free` 控制。

- 每个 AIC 在本窗首次读取远端来源 `s` 的分片时，只需确认 **`Ready[s] >= ticket`**，无需等待其他来源到齐。
- 当 `ticket > S` 时，发送 AIV 复用目标卡的接收槽前，必须确认 **`Free >= ticket - S`**。仅当本地缓存的进度不足时，才主动查询对端的 `Free`。

协调 AIV 在下一窗尚未收齐时仍检查旧窗的释放条件，避免发送方因等待空闲槽而无法继续发送。

## 运行方法

完成[源码构建](build.md)后，在 `python/tla_dist_dsl` 目录下执行以下命令。

### 离线生成 IR

以下命令按单机 8 卡、MXFP8 输入和 UDMA 通信生成前端 IR 并打印到标准输出，无需启动 NPU 内核。`--rank-size` 仅用于离线生成 IR，上卡运行时由 `torchrun` 提供总 rank 数。

```bash
python examples/fusion_ops/alltoall_matmul.py --dump-tlair \
    --rank-size 8 --group-size 8 --format mxfp8 --k 1024
```

### 上卡验证

以下两种配置均使用 UDMA，需使用关闭 relay 的 SHMEM 构建版本。每个节点启动 8 个进程，每个进程使用一张 NPU 卡。脚本默认运行一次，校验输出结果及 `Frontier`、`Free` 的最终值。所有 rank 均输出 `passed=True` 表示校验通过。

两条 `torchrun` 命令均显式指定 BF16 输入。若要验证 MXFP8，将 `--format bf16` 替换为 `--format mxfp8 --k 1024`。脚本默认使用 MXFP8 和 `K = 256`。MXFP8 要求 K 是 `64 × P` 的正整数倍，因此 8 卡和 16 卡都需要调整默认的 K 值。

#### 单机 8 卡

`--group-size 8` 将本机的 8 个 rank 划入同一通信组，组内通过 UDMA 交换输入分片。

```bash
torchrun --standalone --nproc-per-node=8 \
    -- examples/fusion_ops/alltoall_matmul.py --format bf16 --group-size 8
```

#### 双机 16 卡

两个节点各使用 8 张卡，节点内通过 UDMA 通信，节点间使用 RDMA 通信。运行前在两个节点上执行 `shmem-config --diagnose`，确认 SHMEM 已选定可用的 RDMA 后端。DSL 在运行时读取该配置。`--group-size` 取每个节点的 rank 数，因此双机运行时仍设为 8。

在两个节点上将 `MASTER_ADDR` 设为节点 0 的可达 IP 地址，分别设置 `NODE_RANK=0` 和 `NODE_RANK=1`。确保节点 0 上的端口 `29500`（torchrun）和 `8788`（SHMEM）均空闲且可从节点 1 访问。两个节点使用相同的端口配置，分别执行以下命令。

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK}" \
    --master-addr="${MASTER_ADDR}" --master-port=29500 \
    -- examples/fusion_ops/alltoall_matmul.py \
    --format bf16 --group-size 8 --shmem-port 8788
```

## 有效带宽计算

在上述任一 `torchrun` 命令末尾追加 `--benchmark` 即可进行性能测试。脚本默认预热 5 轮、计时 50 轮，可通过 `--warmup` 和 `--iterations` 调整。性能测试仅校验最后一轮的结果，所有 rank 校验通过后由 rank 0 输出统计结果。

脚本在同一条 NPU 流上使用 Event 测量融合耗时。每轮取所有 rank 的最大耗时，再对各轮求平均，得到 `fused_mean_us`（μs）。编译、预热、启动前的跨卡同步和 CPU 校验均不计入该指标。

每轮中，一个源 rank 发往一个远端目标 rank 的有效数据量记为 `peer_bytes`，包括 A 分片及其可选的缩放因子。

| 输入类型 | `peer_bytes`（字节） | 统计范围 |
| --- | --- | --- |
| BF16 | `M × L × 2` | 每行传输 `L` 个元素，每个元素占 2 字节 |
| MXFP8 | `M × (L + L / 32)` | 每个元素占 1 字节，每 32 个元素额外传输 1 字节的缩放因子 |

每个 rank 向其余 `P - 1` 个 rank 发送分片。只统计远端发送量，不计入本地分片、接收数据和同步信号。

```text
remote_bytes_per_rank   = peer_bytes × (P - 1)
effective_GBps_per_rank = remote_bytes_per_rank / (fused_mean_us × 1000)
```

`effective_GBps_per_rank` 表示每卡有效带宽，单位为十进制 GB/s。分母包含矩阵乘法和通信的融合耗时，不能直接与单独执行 AllToAll 时的链路带宽比较。
